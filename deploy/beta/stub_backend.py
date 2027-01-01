"""Stand-in for `shnu serve` /chat, for deploy/beta_space/smoke_test.py (echoes; fakes a call, a hand-off, a 413)."""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def _s(self,c,o):
        b=json.dumps(o).encode(); self.send_response(c); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self._s(200,{"status":"ok","model":"stub"})
    def do_POST(self):
        req=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        last=req["messages"][-1]["content"]
        if "slow" in last:
            time.sleep(4)
        if "long" in last: return self._s(413,{"error":"too long"})
        if req.get("tools") and "weather" in last:
            return self._s(200,{"message":{"role":"assistant","content":'<tool_call>{"name":"get_weather","arguments":{"city":"Mysore"}}</tool_call>'},"tool_call":{"name":"get_weather","arguments":{"city":"Bengaluru" if "Bengaluru" in last else "Mysore"}},"handoff":False,"route":"tool_caller"})
        if req.get("tools") and "flight" in last:
            return self._s(200,{"message":{"role":"assistant","content":"<handoff/>"},"tool_call":None,"handoff":True,"route":"tool_caller"})
        if "tip" in last:
            return self._s(200,{"message":{"role":"assistant","content":"Take a break from your workout routine and take a few minutes to rest. This will help you feel more energized and refreshed, which can lead to better sleep."},"tool_call":None,"handoff":False,"route":"shnu","trimmed_turns":0,"new_tokens":30})
        self._s(200,{"message":{"role":"assistant","content":f"echo {len(req['messages'])} msgs: {last}"},"tool_call":None,"handoff":False,"route":"shnu","trimmed_turns":0,"new_tokens":5})
ThreadingHTTPServer(("127.0.0.1",int(sys.argv[1])),H).serve_forever()
