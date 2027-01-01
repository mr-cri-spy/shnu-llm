#!/usr/bin/env bash
# End-to-end check on the VM: the model answers a tool request with a call and a plain request with text,
# and the page answers through a real login. Prints CHECK OK.
set -euo pipefail
ENV=/etc/shnu-beta/env
for i in $(seq 1 120); do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break; sleep 5; done
curl -fsS http://127.0.0.1:8000/health; echo
TOOL='{"messages":[{"role":"user","content":"What is the weather in Mysore right now?"}],"max_new_tokens":64,"tools":[{"name":"get_weather","description":"Current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]}'
CHAT='{"messages":[{"role":"user","content":"Give me one tip for a good morning routine."}],"max_new_tokens":64}'
T=$(curl -fsS -H 'Content-Type: application/json' -d "$TOOL" http://127.0.0.1:8000/chat); echo "tool: $T"
C=$(curl -fsS -H 'Content-Type: application/json' -d "$CHAT" http://127.0.0.1:8000/chat); echo "chat: $C"
echo "$T" | grep -q '"name": "get_weather"' || { echo "no get_weather call"; exit 5; }
echo "$C" | grep -q '"tool_call": null' || { echo "plain chat returned a call"; exit 5; }
PAIR=$(sudo grep '^BETA_USERS=' "$ENV" | cut -d= -f2- | cut -d';' -f1)
JAR=$(mktemp)
curl -fsS -c "$JAR" -H 'Content-Type: application/json' -d "{\"name\":\"${PAIR%%:*}\",\"password\":\"${PAIR#*:}\"}" http://127.0.0.1:7860/api/login >/dev/null
P=$(curl -fsS -b "$JAR" -H 'Content-Type: application/json' -d '{"message":"Say hello in one short sentence.","history":[],"conversation":"check"}' http://127.0.0.1:7860/api/chat)
rm -f "$JAR"; echo "page: $P"
echo "$P" | grep -q '"kind":"text"' || { echo "page chat failed"; exit 6; }
echo "CHECK OK"
