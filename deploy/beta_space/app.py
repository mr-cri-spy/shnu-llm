"""SHNU GPT private beta (Mashnu AI).

A small chat page over the private model repo Kirancrispy/shnu-gpt, for a few invited testers.

How it runs: at start the Space downloads the pinned SHNU GPT release and the tool-call adapter (needs the Space
secret HF_TOKEN with read access to the model repo), starts the tested `shnu serve` /chat endpoint on localhost
and puts this Gradio page in front of it. Chats, thumbs up/down and written feedback go to a JSONL file that is
pushed every few minutes to the private dataset Kirancrispy/shnu-gpt-beta-logs (only if that dataset is
private; otherwise nothing is pushed).

Optional: the secret BETA_USERS ("name:password;name2:password2") turns on a login page for testers.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import gradio as gr

MODEL_REPO = os.environ.get("SHNU_REPO", "Kirancrispy/shnu-gpt")
MODEL_REV = os.environ.get("SHNU_REVISION", "b43890a2816e7468c6bb4627fc3e5ef1c21dc7b8")
TOOL_BASE = "Qwen/Qwen2.5-0.5B-Instruct"
TOOL_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
ADAPTER_FILE = "tool_caller/exp036_lora.pt"
LOG_REPO = os.environ.get("LOG_REPO", "Kirancrispy/shnu-gpt-beta-logs")
LOG_EVERY_MIN = float(os.environ.get("LOG_EVERY_MIN", "5"))
PORT = int(os.environ.get("SHNU_PORT", "8000"))
BACKEND = os.environ.get("SHNU_BACKEND_URL") or f"http://127.0.0.1:{PORT}"   # set in tests to a stub
MAX_USER_CHARS = 1000
MAX_NEW_TOKENS = 128
TOKEN = os.environ.get("HF_TOKEN") or None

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

# ---------------------------------------------------------------------------------------------- logging
LOG_DIR = Path(os.environ.get("LOG_DIR", "beta_logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / f"events-{dt.datetime.now(dt.timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}.jsonl"
_log_lock = threading.Lock()
scheduler = None
LOG_STATUS = "local only"


def _start_log_push():
    """Push LOG_DIR to the private logs dataset every LOG_EVERY_MIN minutes, only if that dataset is private."""
    global scheduler, LOG_STATUS
    if not TOKEN or os.environ.get("DISABLE_LOG_PUSH"):
        LOG_STATUS = "local only (no HF_TOKEN)" if not TOKEN else "local only (push disabled)"
        return
    try:
        from huggingface_hub import CommitScheduler, HfApi
        api = HfApi(token=TOKEN)
        api.create_repo(LOG_REPO, repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(LOG_REPO, repo_type="dataset").private:
            LOG_STATUS = f"local only ({LOG_REPO} is not private, refusing to push)"
            return
        scheduler = CommitScheduler(repo_id=LOG_REPO, repo_type="dataset", folder_path=LOG_DIR,
                                    path_in_repo="events", every=LOG_EVERY_MIN, private=True, token=TOKEN)
        LOG_STATUS = f"pushed to private dataset {LOG_REPO} every {LOG_EVERY_MIN:g} min"
    except Exception as e:                      # logging must never take the demo down
        LOG_STATUS = f"local only (push setup failed: {type(e).__name__})"
        print("log push setup failed:", repr(e), flush=True)


def log_event(event: str, **fields) -> None:
    rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"), "event": event, **fields}
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    lock = scheduler.lock if scheduler is not None else _log_lock
    with lock:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line)


# ---------------------------------------------------------------------------------------------- backend
BACKEND_STATE = {"status": "starting", "detail": "", "started": time.time(), "health": None}


def _health(timeout: float = 5.0):
    with urllib.request.urlopen(f"{BACKEND}/health", timeout=timeout) as r:
        return json.loads(r.read())


def _start_backend() -> None:
    """Download the pinned release and run `shnu serve` with the tool-call model (the path tested on Kaggle)."""
    try:
        if not os.environ.get("SHNU_BACKEND_URL"):
            from huggingface_hub import hf_hub_download
            BACKEND_STATE["detail"] = "downloading the tool-call adapter"
            adapter = hf_hub_download(MODEL_REPO, ADAPTER_FILE, revision=MODEL_REV, token=TOKEN)
            BACKEND_STATE["detail"] = "loading SHNU GPT and the tool-call model"
            cmd = [sys.executable, "-m", "shnu_llm.cli", "serve", "--hf-repo", MODEL_REPO, "--hf-revision", MODEL_REV,
                   "--host", "127.0.0.1", "--port", str(PORT), "--label", "shnu-gpt",
                   "--tool-model", TOOL_BASE, "--tool-model-revision", TOOL_REV, "--tool-adapter", adapter,
                   "--tool-device", "cpu", "--tool-label", "shnu-tool-caller"]
            proc = subprocess.Popen(cmd)
        else:
            proc = None
        deadline = time.time() + 1200
        while time.time() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"shnu serve exited with code {proc.returncode}")
            try:
                BACKEND_STATE["health"] = _health()
                BACKEND_STATE.update(status="ready", detail="")
                print("backend ready:", json.dumps(BACKEND_STATE["health"]), flush=True)
                log_event("backend_ready", seconds=round(time.time() - BACKEND_STATE["started"], 1))
                return
            except Exception:
                time.sleep(3)
        raise RuntimeError("backend did not answer /health within 20 minutes")
    except Exception as e:
        BACKEND_STATE.update(status="failed", detail=f"{type(e).__name__}: {e}")
        print("backend failed:", repr(e), flush=True)
        log_event("backend_failed", error=f"{type(e).__name__}: {e}")


def call_chat(messages, use_tools: bool, timeout: float = 180.0):
    """POST /chat; waits while the single CPU model is busy. Returns (http status, payload)."""
    body = {"messages": messages, "max_new_tokens": MAX_NEW_TOKENS}
    if use_tools:
        body["tools"] = DEMO_TOOLS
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


def render_reply(status: int, payload: dict) -> tuple[str, str]:
    """(text shown to the tester, raw assistant turn kept for the next request; '' = keep nothing)."""
    if status == 200:
        raw = ((payload.get("message") or {}).get("content") or "").strip()
        call = payload.get("tool_call")
        if call:
            args = json.dumps(call.get("arguments", {}), ensure_ascii=False)
            return (f"🔧 SHNU would call **{call.get('name')}** with `{args}`\n\n"
                    "_Demo tools don't run in this beta; this shows the call SHNU chose._"), raw
        if payload.get("handoff"):
            return ("↪️ SHNU handed this off: none of the demo tools fits this request, so a real assistant "
                    "would pass it to a person or a bigger model."), raw
        if not raw:
            return "_(SHNU returned an empty reply. A 👎 on this helps.)_", ""
        return raw, raw
    if status == 413:
        return "That message is too long for SHNU (about 256 tokens). Could you try a shorter one?", ""
    if status == 504:
        return "SHNU took too long on that one. Please try again.", ""
    if status == 0:
        return "SHNU isn't reachable right now. Please try again in a minute.", ""
    return f"Something went wrong (error {status}). Please try again.", ""


# ---------------------------------------------------------------------------------------------- handlers
def _user(request) -> str | None:
    return getattr(request, "username", None) if request is not None else None


def new_session():
    return {"id": uuid.uuid4().hex[:12], "convo": [], "turn": 0}


def respond(message: str, history: list, use_tools: bool, session: dict, request: gr.Request = None):
    history = list(history or [])
    session = session or new_session()
    message = (message or "").strip()
    if not message:
        return "", history, session
    if len(message) > MAX_USER_CHARS:
        history += [{"role": "user", "content": message[:200] + "…"},
                    {"role": "assistant", "content": f"Please keep messages under {MAX_USER_CHARS} characters."}]
        return "", history, session
    if BACKEND_STATE["status"] != "ready":
        note = ("SHNU is still starting up (loading the models takes a few minutes after the page wakes). "
                "Please try again shortly." if BACKEND_STATE["status"] == "starting"
                else "SHNU failed to start. Kiran has been told through the logs.")
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": note}]
        log_event("not_ready", session=session["id"], user=_user(request), backend=BACKEND_STATE["status"])
        return "", history, session

    convo = session["convo"] + [{"role": "user", "content": message}]
    t0 = time.time()
    status, payload = call_chat(convo, use_tools)
    latency = round(time.time() - t0, 2)
    shown, raw = render_reply(status, payload)
    session["turn"] += 1
    session["convo"] = (convo + [{"role": "assistant", "content": raw}]) if raw else session["convo"]
    history += [{"role": "user", "content": message}, {"role": "assistant", "content": shown}]
    log_event("chat", session=session["id"], user=_user(request), turn=session["turn"],
              chat_index=len(history) - 1, demo_tools=bool(use_tools), status=status, latency_s=latency,
              route=payload.get("route"), tool_call=payload.get("tool_call"), handoff=payload.get("handoff"),
              trimmed_turns=payload.get("trimmed_turns"), new_tokens=payload.get("new_tokens"),
              error=payload.get("error"), user_message=message, reply=raw or shown)
    return "", history, session


def on_like(data: gr.LikeData, session: dict, request: gr.Request = None):
    session = session or new_session()
    log_event("rating", session=session["id"], user=_user(request), chat_index=data.index,
              liked=data.liked, reply=data.value if isinstance(data.value, str) else json.dumps(data.value)[:2000])


def send_feedback(text: str, session: dict, request: gr.Request = None):
    text = (text or "").strip()
    if not text:
        return "", "Type something first."
    session = session or new_session()
    log_event("feedback", session=session["id"], user=_user(request), text=text[:4000])
    return "", "Thanks, your feedback was saved."


def clear_chat(session: dict):
    session = session or new_session()
    log_event("clear", session=session["id"], turns=session.get("turn", 0))
    return [], new_session()


def status_text() -> str:
    s = BACKEND_STATE["status"]
    if s == "ready":
        return "🟢 SHNU is ready."
    if s == "starting":
        waited = int(time.time() - BACKEND_STATE["started"])
        return f"🟡 Starting up ({BACKEND_STATE['detail'] or 'loading'}, {waited}s so far). Chats work once this turns green."
    return f"🔴 SHNU failed to start: {BACKEND_STATE['detail']}"


INTRO = """# SHNU GPT · private beta
**By Mashnu AI.** SHNU GPT is a 125M-parameter language model that Mashnu AI trained from scratch; it writes every
reply you read. When demo tools are on, a tool-call model that Mashnu AI fine-tuned on an open base
(Qwen2.5-0.5B-Instruct, Apache-2.0) decides whether to call a tool.

**Please know:** this is an early, small model. It often gets facts, maths and reasoning wrong, works in English only,
and is not for advice. Chats, ratings and feedback on this page are saved privately so Mashnu AI can improve SHNU;
please don't share personal details. Use 👍 / 👎 on replies, and the box below for anything else."""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="SHNU GPT private beta") as demo:
        session = gr.State(None)
        gr.Markdown(INTRO)
        status = gr.Markdown(status_text())
        chatbot = gr.Chatbot(label="SHNU GPT", height=460)
        with gr.Row():
            box = gr.Textbox(placeholder="Message SHNU…", show_label=False, scale=5, max_lines=4)
            send = gr.Button("Send", variant="primary", scale=1)
        with gr.Row():
            tools = gr.Checkbox(value=False, label="Demo tools (weather, currency, reminders): see which tool SHNU would call")
            clear = gr.Button("New chat", scale=0)
        with gr.Accordion("Send feedback", open=False):
            fb = gr.Textbox(placeholder="What worked, what didn't, what you'd use SHNU for…", lines=3, show_label=False)
            fb_send = gr.Button("Send feedback")
            fb_note = gr.Markdown("")

        demo.load(new_session, None, session)
        send.click(respond, [box, chatbot, tools, session], [box, chatbot, session], concurrency_limit=1,
                   api_name="chat")
        box.submit(respond, [box, chatbot, tools, session], [box, chatbot, session], concurrency_limit=1,
                   api_name=False)
        chatbot.like(on_like, [session], None)
        fb_send.click(send_feedback, [fb, session], [fb, fb_note], api_name="feedback")
        clear.click(clear_chat, [session], [chatbot, session], api_name="clear")
        gr.Timer(5).tick(status_text, None, status)
        gr.Markdown(f"<small>Logging: {LOG_STATUS}. Model revision {MODEL_REV[:7]}.</small>")
    return demo


def _auth():
    raw = os.environ.get("BETA_USERS", "").strip()
    pairs = [p.split(":", 1) for p in raw.split(";") if ":" in p]
    return [(u.strip(), pw.strip()) for u, pw in pairs if u.strip() and pw.strip()] or None


_start_log_push()
threading.Thread(target=_start_backend, daemon=True).start()
demo = build_demo()

if __name__ == "__main__":
    auth = _auth()
    demo.queue(default_concurrency_limit=4).launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        auth=auth, auth_message="SHNU GPT private beta: sign in with the name and password Mashnu AI sent you."
        if auth else None, ssr_mode=False)
