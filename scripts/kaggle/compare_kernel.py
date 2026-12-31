"""Kaggle CPU kernel (also checks prompt token counts against the GPU rows): the GPU gate eval's verdict on the exact cases the end-to-end check samples (first 40 of
each held-out category, as scripts/e2e_chat.py picks them), to tell a CPU-vs-GPU gap from a hard sample.

Inputs (walked from /kaggle/input): exp036_cases.jsonl (kirancrispy/shnu-gpt-decoding version 26) and the SHNU
tokenizer for the data build. Prints COMPARE lines. No model is loaded.
"""
import hashlib
import json
import os
import subprocess
import sys

COMMIT = "@@COMMIT@@"
REPO = "/kaggle/temp/cmp"
GORILLA = "/kaggle/temp/gorilla_cmp"
DATA = "/kaggle/temp/sft_cmp"
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
EXP = json.load(open(f"{REPO}/configs/exp030.json"))
B = json.load(open(f"{REPO}/configs/exp021.json"))["data"]["bfcl"]
ENV = {k: v for k, v in os.environ.items() if k != "SHNU_EXP_CONFIG"}
cases, toks = None, []
for d, _, fs in os.walk("/kaggle/input"):
    for f in fs:
        if f == "exp036_cases.jsonl":
            cases = os.path.join(d, f)
        if f == "shnu_bpe.json":
            toks.append(os.path.join(d, f))
tok = next((t for t in sorted(toks)
            if hashlib.sha256(open(t, "rb").read()).hexdigest() == EXP["data"]["tokenizer_sha256"]), None)
print("inputs:", cases, tok, flush=True)
if not cases or not tok:
    sys.exit(2)
subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", B["repo"], GORILLA], check=True)
subprocess.run(["git", "-C", GORILLA, "checkout", "-q", B["commit"], "--", B["dir"]], check=True)
rc = subprocess.run([sys.executable, f"{REPO}/scripts/prepare_sft_exp022.py", "--tokenizer", tok, "--bfcl",
                     os.path.join(GORILLA, B["dir"]), "--out", DATA], cwd=REPO,
                    env=dict(ENV, SHNU_EXP_CONFIG="configs/exp030.json")).returncode
if rc:
    sys.exit(rc)
code = f"""
import json, sys
sys.path.insert(0, "{REPO}/scripts"); sys.path.insert(0, "{REPO}/src")
import run_exp022 as R22
from run_exp016 import load_jsonl
held = R22.held_out_cases(load_jsonl("{DATA}/val.jsonl"))
from transformers import AutoTokenizer
from shnu_llm import open_model as OM
qt = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775")
seen, pick, ntok = dict(), [], dict()
for c in held:
    if seen.get(c["category"], 0) < 40:
        pick.append((c["id"], c["category"])); seen[c["category"]] = seen.get(c["category"], 0) + 1
        chat, tools = OM.to_chat(c["messages"])
        pr = qt.apply_chat_template(chat, tools=tools, tokenize=False, add_generation_prompt=True)
        ntok[(c["id"], c["category"])] = len(qt(pr, add_special_tokens=False)["input_ids"])
dup = dict()
for c in held:
    dup[(c["id"], c["category"])] = dup.get((c["id"], c["category"]), 0) + 1
print("DUPKEYS", sum(1 for v in dup.values() if v > 1), flush=True)
rows = dict()
for l in open("{cases}"):
    r = json.loads(l); rows[(r["id"], r["category"])] = r
by = dict()
for k in pick:
    r = rows.get(k) or rows.get((k[0], "glaive_promise_end"))
    b = by.setdefault(k[1], dict(n=0, gpu_ok=0, missing=0, errors=dict()))
    b["n"] += 1
    if r is None:
        b["missing"] += 1; continue
    b["gpu_ok"] += bool(r["correct"])
    b["tok_match"] = b.get("tok_match", 0) + (r.get("prompt_tokens") == ntok[k])
    if r.get("prompt_tokens") != ntok[k] and b.get("shown", 0) < 3:
        b["shown"] = b.get("shown", 0) + 1
        print("TOKDIFF", k[1], r.get("prompt_tokens"), ntok[k], json.dumps(r.get("raw_reply", ""))[:160], flush=True)
    if not r["correct"]:
        b["errors"][r["error"]] = b["errors"].get(r["error"], 0) + 1
for k, v in by.items():
    print("COMPARE", k, json.dumps(v), flush=True)
"""
sys.exit(subprocess.run([sys.executable, "-c", code], cwd=REPO,
                        env=dict(ENV, SHNU_EXP_CONFIG="configs/exp030.json")).returncode)
