"""Smoke test for the private beta page against a stand-in /chat server (no models needed).

    python deploy/beta_space/stub_backend.py 8911 &
    SHNU_BACKEND_URL=http://127.0.0.1:8911 DISABLE_LOG_PUSH=1 LOG_DIR=/tmp/beta_logs GRADIO_SERVER_PORT=7861 \
        python deploy/beta_space/app.py &
    python deploy/beta_space/smoke_test.py http://127.0.0.1:7861/

Checks: multi-turn history reaches /chat, a tool call and a hand-off are shown as such, a too-long message gets a
plain note, feedback saves, and "New chat" starts a fresh conversation.
"""
import sys

from gradio_client import Client

c = Client(sys.argv[1], verbose=False)
text = lambda h: h[-1]["content"][0]["text"]
h = []
_, h = c.predict("hello SHNU", h, False, api_name="/chat"); assert text(h) == "echo 1 msgs: hello SHNU", text(h)
_, h = c.predict("and again", h, False, api_name="/chat"); assert text(h) == "echo 3 msgs: and again", text(h)
_, h = c.predict("weather in Mysore?", h, True, api_name="/chat"); assert "get_weather" in text(h), text(h)
_, h = c.predict("book a flight", h, True, api_name="/chat"); assert "handed this off" in text(h), text(h)
_, h = c.predict("a long one", h, False, api_name="/chat"); assert "too long" in text(h), text(h)
assert c.predict("nice", api_name="/feedback")[1].startswith("Thanks")
c.predict(api_name="/clear")
_, h = c.predict("fresh start", [], False, api_name="/chat"); assert text(h) == "echo 1 msgs: fresh start", text(h)
print("SMOKE OK")
