"""SHNU GPT private beta: web page, tester logins, ratings, feedback and usage logs.

This app sits in front of the tested `shnu serve` /chat endpoint (run separately on localhost, see
deploy/beta/oracle/). It never loads a model itself. Run:

    SHNU_BACKEND_URL=http://127.0.0.1:8000 BETA_USERS="asha:pw;ravi:pw" SESSION_SECRET=... \
        uvicorn server:app --host 127.0.0.1 --port 7860        # from deploy/beta/

Environment
  SHNU_BACKEND_URL   the `shnu serve` address (default http://127.0.0.1:8000)
  BETA_USERS         "name:password;name2:password2". Without it the page opens with no login (local use only).
  SESSION_SECRET     key that signs login cookies (required when BETA_USERS is set)
  COOKIE_SECURE      "1" behind HTTPS (default), "0" for plain local http
  LOG_DIR            where events-*.jsonl go (default ./beta_logs)
  HF_TOKEN, LOG_REPO also push LOG_DIR to that private HF dataset every LOG_EVERY_MIN minutes (refused if public)
  MESSAGES_PER_HOUR  per tester (default 60)
"""
from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
BACKEND = os.environ.get("SHNU_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL_REV = os.environ.get("SHNU_REVISION", "b43890a2816e7468c6bb4627fc3e5ef1c21dc7b8")
MAX_USER_CHARS = 1000
MAX_HISTORY_TURNS = 24
MAX_NEW_TOKENS = 128
PER_HOUR = int(os.environ.get("MESSAGES_PER_HOUR", "60"))
COOKIE = "shnu_beta"
COOKIE_DAYS = 14
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "1") != "0"

DEMO_TOOLS = [
    {"name": "get_weather", "description": "Current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                    "required": ["city"]}},
    {"name": "convert_currency", "description": "Convert an amount of money from one currency to another.",
     "parameters": {"type": "object", "properties": {
         "amount": {"type": "number"}, "from_currency": {"type": "string", "description": "e.g. USD"},
         "to_currency": {"type": "string", "description": "e.g. INR"}},
         "required": ["amount", "from_currency", "to_currency"]}},
    {"name": "set_reminder", "description": "Set a reminder for the user.",
     "parameters": {"type": "object", "properties": {
         "text": {"type": "string", "description": "What to remind about"},
         "time": {"type": "string", "description": "When, e.g. 'tomorrow 9 AM'"}},
         "required": ["text", "time"]}},
]


# --------------------------------------------------------------------------------------------- users & sessions
def _users() -> dict[str, str]:
    raw = os.environ.get("BETA_USERS", "").strip()
    out = {}
    for pair in raw.split(";"):
        if ":" in pair:
            u, pw = (s.strip() for s in pair.split(":", 1))
            if u and pw:
                out[u] = pw
    return out


USERS = _users()
OPEN_ACCESS = not USERS
SECRET = os.environ.get("SESSION_SECRET", "")
if USERS and len(SECRET) < 32:
    raise SystemExit("SESSION_SECRET (32+ characters) is required when BETA_USERS is set")
if OPEN_ACCESS:
    SECRET = SECRET or secrets.token_hex(32)
    print("WARNING: BETA_USERS is not set, so the page needs no login. Use only on localhost.", flush=True)


def _sign(value: str) -> str:
    mac = hmac.new(SECRET.encode(), value.encode(), hashlib.sha256).hexdigest()
    return f"{value}|{mac}"


def make_cookie(user: str) -> str:
    return _sign(f"{user}|{int(time.time()) + COOKIE_DAYS * 86400}")


def read_cookie(raw: str | None) -> str | None:
    if not raw or raw.count("|") != 2:
        return None
    user, exp, mac = raw.split("|")
    good = hmac.new(SECRET.encode(), f"{user}|{exp}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(mac, good) or not exp.isdigit() or int(exp) < time.time():
        return None
    return user if (OPEN_ACCESS or user in USERS) else None


def current_user(request: Request) -> str | None:
    if OPEN_ACCESS:
        return read_cookie(request.cookies.get(COOKIE)) or "local"
    return read_cookie(request.cookies.get(COOKIE))


_login_fails: dict[str, deque] = defaultdict(deque)
_sent: dict[str, deque] = defaultdict(deque)


def _window(q: deque, seconds: float) -> deque:
    now = time.time()
    while q and q[0] < now - seconds:
        q.popleft()
    return q


# --------------------------------------------------------------------------------------------- logging
LOG_DIR = Path(os.environ.get("LOG_DIR", "beta_logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / f"events-{dt.datetime.now(dt.timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}.jsonl"
_log_lock = threading.Lock()
scheduler = None
LOG_STATUS = "local file only"


def start_log_push() -> None:
    """Push LOG_DIR to a private HF dataset; refuse when the dataset is public."""
    global scheduler, LOG_STATUS
    token, repo = os.environ.get("HF_TOKEN"), os.environ.get("LOG_REPO")
    if not token or not repo:
        return
    try:
        from huggingface_hub import CommitScheduler, HfApi
        api = HfApi(token=token)
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(repo, repo_type="dataset").private:
            LOG_STATUS = f"local file only ({repo} is public, so nothing is pushed)"
            return
        every = float(os.environ.get("LOG_EVERY_MIN", "5"))
        scheduler = CommitScheduler(repo_id=repo, repo_type="dataset", folder_path=LOG_DIR, path_in_repo="events",
                                    every=every, private=True, token=token)
        LOG_STATUS = f"pushed to the private dataset {repo} every {every:g} min"
    except Exception as e:                 # logging never takes the page down
        LOG_STATUS = f"local file only (push setup failed: {type(e).__name__})"
    print("logs:", LOG_STATUS, flush=True)


def log_event(event: str, **fields) -> None:
    rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
           "event": event, **fields}
    lock = scheduler.lock if scheduler is not None else _log_lock
    with lock, LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------------- backend calls
_gen_lock = asyncio.Lock()          # the CPU model answers one request at a time; the rest wait their turn
_waiting = 0


def _post_chat(body: dict, timeout: float = 180.0):
    data = json.dumps(body).encode()
    end = time.time() + timeout
    while True:
        req = urllib.request.Request(f"{BACKEND}/chat", data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                payload = json.loads(e.read())
            except Exception:
                payload = {"error": str(e)}
            if e.code == 503 and time.time() < end:
                time.sleep(1.0)
                continue
            return e.code, payload
        except Exception as e:
            return 0, {"error": f"{type(e).__name__}: {e}"}


def backend_health() -> dict | None:
    try:
        with urllib.request.urlopen(f"{BACKEND}/health", timeout=3) as r:
            return json.loads(r.read())
    except Exception:
        return None


def shape_reply(status: int, payload: dict) -> dict:
    """What the page shows: kind = text | call | handoff | notice."""
    if status == 200:
        raw = ((payload.get("message") or {}).get("content") or "").strip()
        if payload.get("tool_call"):
            return {"kind": "call", "call": payload["tool_call"], "raw": raw}
        if payload.get("handoff"):
            return {"kind": "handoff", "raw": raw}
        if raw:
            return {"kind": "text", "text": raw, "raw": raw}
        return {"kind": "notice", "text": "SHNU returned an empty reply. Rate it 👎 so it gets looked at."}
    notices = {413: "That message is longer than SHNU can read (about 256 tokens). Try a shorter one.",
               504: "SHNU took too long on that one. Send it again or try a simpler question.",
               0: "SHNU isn't answering right now. It may still be starting up; try again in a minute."}
    return {"kind": "notice", "text": notices.get(status, f"SHNU couldn't answer (error {status}). Try again.")}


# --------------------------------------------------------------------------------------------- app
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

CSP = ("default-src 'self'; style-src 'self' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
       "img-src 'self' data:; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
       "form-action 'self'")


@app.middleware("http")
async def headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["Content-Security-Policy"] = CSP
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["X-Robots-Tag"] = "noindex, nofollow"
    if request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.on_event("startup")
async def _startup():
    start_log_push()
    log_event("server_start", open_access=OPEN_ACCESS, testers=len(USERS))


@app.get("/")
async def index(request: Request):
    if not current_user(request):
        return RedirectResponse("/login", status_code=303)
    return FileResponse(STATIC / "index.html")


@app.get("/login")
async def login_page(request: Request):
    if current_user(request) and not OPEN_ACCESS:
        return RedirectResponse("/", status_code=303)
    return FileResponse(STATIC / "login.html")


@app.get("/robots.txt")
async def robots():
    return Response("User-agent: *\nDisallow: /\n", media_type="text/plain")


@app.post("/api/login")
async def login(request: Request):
    ip = request.client.host if request.client else "?"
    if len(_window(_login_fails[ip], 600)) >= 10:
        return JSONResponse({"error": "Too many tries. Wait ten minutes and sign in again."}, 429)
    try:
        body = await request.json()
        name, pw = str(body.get("name", "")).strip(), str(body.get("password", ""))
    except Exception:
        return JSONResponse({"error": "Enter your name and password."}, 400)
    want = USERS.get(name) if not OPEN_ACCESS else pw
    if want is None or not hmac.compare_digest(want.encode(), pw.encode()):
        _login_fails[ip].append(time.time())
        log_event("login_failed", user=name[:64])
        return JSONResponse({"error": "That name and password don't match. Check the message from Mashnu AI."}, 401)
    log_event("login", user=name)
    resp = JSONResponse({"ok": True})
    resp.set_cookie(COOKIE, make_cookie(name), max_age=COOKIE_DAYS * 86400, httponly=True, samesite="strict",
                    secure=COOKIE_SECURE)
    return resp


@app.post("/api/logout")
async def logout(request: Request):
    user = current_user(request)
    if user:
        log_event("logout", user=user)
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE)
    return resp


def _need_user(request: Request):
    user = current_user(request)
    if not user:
        return None, JSONResponse({"error": "Sign in again to keep chatting."}, 401)
    return user, None


@app.get("/api/status")
async def status(request: Request):
    user, err = _need_user(request)
    if err:
        return err
    health = await asyncio.to_thread(backend_health)
    return {"ready": bool(health), "user": user, "waiting": _waiting, "busy": _gen_lock.locked(),
            "model_revision": MODEL_REV[:7], "logging": LOG_STATUS, "open_access": OPEN_ACCESS}


@app.post("/api/chat")
async def chat(request: Request):
    global _waiting
    user, err = _need_user(request)
    if err:
        return err
    try:
        body = await request.json()
        message = str(body.get("message", "")).strip()
        history = body.get("history") or []
        use_tools = bool(body.get("demo_tools"))
        conv = str(body.get("conversation", ""))[:40] or uuid.uuid4().hex[:12]
    except Exception:
        return JSONResponse({"error": "Bad request."}, 400)
    if not message:
        return JSONResponse({"error": "Type a message first."}, 400)
    if len(message) > MAX_USER_CHARS:
        return JSONResponse({"error": f"Keep messages under {MAX_USER_CHARS} characters."}, 400)
    if not isinstance(history, list) or not all(
            isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
            and 0 < len(m["content"]) <= 4000 for m in history):
        return JSONResponse({"error": "Start a new chat; this one got out of step."}, 400)
    if len(_window(_sent[user], 3600)) >= PER_HOUR:
        return JSONResponse({"error": f"You've sent {PER_HOUR} messages this hour. Take a break and come back soon."}, 429)
    _sent[user].append(time.time())

    messages = [{"role": m["role"], "content": m["content"]} for m in history[-MAX_HISTORY_TURNS:]]
    messages.append({"role": "user", "content": message})
    req = {"messages": messages, "max_new_tokens": MAX_NEW_TOKENS}
    if use_tools:
        req["tools"] = DEMO_TOOLS
    _waiting += 1
    try:
        async with _gen_lock:
            t0 = time.time()
            code, payload = await asyncio.to_thread(_post_chat, req)
            latency = round(time.time() - t0, 2)
    finally:
        _waiting -= 1
    shaped = shape_reply(code, payload)
    turn = len(messages)
    log_event("chat", user=user, conversation=conv, turn=turn, demo_tools=use_tools, status=code,
              latency_s=latency, route=payload.get("route"), kind=shaped["kind"],
              tool_call=payload.get("tool_call"), handoff=payload.get("handoff"),
              trimmed_turns=payload.get("trimmed_turns"), new_tokens=payload.get("new_tokens"),
              error=payload.get("error"), user_message=message, reply=shaped.get("raw") or shaped.get("text"))
    return {**shaped, "conversation": conv, "turn": turn, "latency_s": latency}


@app.post("/api/rate")
async def rate(request: Request):
    user, err = _need_user(request)
    if err:
        return err
    try:
        body = await request.json()
        liked = body.get("liked")
        assert liked in (True, False, None)
        log_event("rating", user=user, conversation=str(body.get("conversation", ""))[:40],
                  turn=int(body.get("turn", -1)), liked=liked, note=str(body.get("note", ""))[:1000])
    except Exception:
        return JSONResponse({"error": "Bad request."}, 400)
    return {"ok": True}


@app.post("/api/feedback")
async def feedback(request: Request):
    user, err = _need_user(request)
    if err:
        return err
    try:
        text = str((await request.json()).get("text", "")).strip()
    except Exception:
        return JSONResponse({"error": "Bad request."}, 400)
    if not text:
        return JSONResponse({"error": "Write something first."}, 400)
    log_event("feedback", user=user, text=text[:4000])
    return {"ok": True}
