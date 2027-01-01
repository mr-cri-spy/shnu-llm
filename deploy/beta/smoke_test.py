"""Smoke test for the beta web app against the stand-in backend (no models, no network).

    python deploy/beta/stub_backend.py 8911 &
    cd deploy/beta && SHNU_BACKEND_URL=http://127.0.0.1:8911 BETA_USERS="asha:pw1" COOKIE_SECURE=0 \
        SESSION_SECRET=$(python -c 'import secrets;print(secrets.token_hex(32))') LOG_DIR=/tmp/beta_logs \
        uvicorn server:app --port 7861 &
    python deploy/beta/smoke_test.py http://127.0.0.1:7861 /tmp/beta_logs
"""
import glob
import http.cookiejar
import json
import sys
import urllib.error
import urllib.request

base, log_dir = sys.argv[1].rstrip("/"), sys.argv[2]
jar = http.cookiejar.CookieJar()
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def call(path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with op.open(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


assert call("/api/chat", {"message": "hi"})[0] == 401, "chat must need a login"
assert call("/api/login", {"name": "asha", "password": "nope"})[0] == 401
assert call("/api/login", {"name": "asha", "password": "pw1"}) == (200, {"ok": True})
code, s = call("/api/status"); assert code == 200 and s["ready"] and s["user"] == "asha", s
code, r = call("/api/chat", {"message": "hello", "history": []}); assert r["kind"] == "text" and r["text"] == "echo 1 msgs: hello", r
hist = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": r["raw"]}]
code, r = call("/api/chat", {"message": "again", "history": hist}); assert r["text"] == "echo 3 msgs: again", r
code, r = call("/api/chat", {"message": "weather in Mysore", "history": [], "demo_tools": True})
assert r["kind"] == "call" and r["call"]["name"] == "get_weather", r
code, r = call("/api/chat", {"message": "book a flight", "history": [], "demo_tools": True}); assert r["kind"] == "handoff", r
code, r = call("/api/chat", {"message": "a long one", "history": []}); assert r["kind"] == "notice" and "shorter" in r["text"], r
assert call("/api/chat", {"message": "x" * 1001})[0] == 400
assert call("/api/chat", {"message": "hi", "history": [{"role": "system", "content": "x"}]})[0] == 400
assert call("/api/rate", {"conversation": "c1", "turn": 1, "liked": False, "note": "wrong city"}) == (200, {"ok": True})
assert call("/api/feedback", {"text": "nice"}) == (200, {"ok": True})
assert call("/api/feedback", {"text": "  "})[0] == 400
events = [json.loads(l)["event"] for f in glob.glob(f"{log_dir}/*.jsonl") for l in open(f)]
for want in ("login_failed", "login", "chat", "rating", "feedback"):
    assert want in events, (want, events)
assert call("/api/logout", {})[0] == 200 and call("/api/status")[0] == 401
print("SMOKE OK", len(events), "events logged")
