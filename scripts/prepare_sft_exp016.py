#!/usr/bin/env python3
"""Build the EXP-016 general SFT mix (docs/experiments/EXP-016.md): chat, instructions, tool calls.

  python scripts/prepare_sft_exp016.py --tokenizer shnu_bpe.json --out sft_exp016

Sources (all openly licensed; each file's Hub revision and sha256 are written to stats.json):
  - OpenAssistant/oasst1 (Apache-2.0): best-ranked English threads, pinned revision and sha256
    (scripts/prepare_sft_oasst1.py).
  - databricks/databricks-dolly-15k (CC BY-SA 3.0): instruction (+ context) -> response.
  - glaiveai/glaive-function-calling-v2 (Apache-2.0): multi-turn chats with function calls, rewritten
    into the one SHNU tool-call format (src/shnu_llm/toolcall.py); rows that do not parse are dropped.

Every kept conversation fits ``block_size`` tokens with the chat template and ends with an assistant
turn, cut back only at a turn boundary (never mid-turn). Val is chosen by a hash of the example id
(oasst1 keeps its own validation split). glaive train is sampled down to ``--glaive-train`` rows by the
same hash order, so the mix is reproducible. Outputs {train,val}.jsonl and stats.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.sft import tokenize_conversation  # noqa: E402

DOLLY = ("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", "cc-by-sa-3.0")
GLAIVE = ("glaiveai/glaive-function-calling-v2", "glaive-function-calling-v2.json", "apache-2.0")
_GLAIVE_SYS = re.compile(r"^SYSTEM:\s*You are a helpful assistant with access to the following functions\. "
                         r"Use them if required -\s*", re.S)
_TURN = re.compile(r"(USER:|ASSISTANT:|FUNCTION RESPONSE:)")
_CALL = re.compile(r'^<functioncall>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\'(.*)\'\s*\}\s*$', re.S)


def hkey(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def is_val(key: str, per_mille: int = 20) -> bool:
    return hkey(key) % 1000 < per_mille


def dolly_conversation(row: dict):
    inst, ctx, resp = ((row.get(k, "") or "").strip() for k in ("instruction", "context", "response"))
    if not inst or not resp:
        return None
    user = inst if not ctx else f"{inst}\n\n{ctx}"
    return [{"role": "user", "content": user}, {"role": "assistant", "content": resp}]


def _json_objects(text: str):
    dec, i, out = json.JSONDecoder(), 0, []
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            return out
        obj, i = dec.raw_decode(text, i)
        out.append(obj)


def glaive_conversation(system: str, chat: str):
    """Rewrite one glaive row into SHNU messages, or None if any part does not parse cleanly."""
    m = _GLAIVE_SYS.match(system or "")
    tools = []
    if m:
        try:
            tools = _json_objects(system[m.end():])
        except ValueError:
            return None
        if not tools or not all(isinstance(t, dict) and isinstance(t.get("name"), str) for t in tools):
            return None
    parts = _TURN.split((chat or "").replace("<|endoftext|>", " "))
    msgs = [{"role": "system", "content": TC.system_prompt(tools)}] if tools else []
    role_of = {"USER:": "user", "ASSISTANT:": "assistant", "FUNCTION RESPONSE:": "tool"}
    for tag, body in zip(parts[1::2], parts[2::2]):
        body = body.strip()
        if not body:
            return None
        role = role_of[tag]
        if role == "assistant" and body.startswith("<functioncall>"):
            c = _CALL.match(body)
            if not c or not tools or c.group(1) not in {t["name"] for t in tools}:
                return None
            try:
                args = json.loads(c.group(2))
            except ValueError:
                return None
            if not isinstance(args, dict):
                return None
            body = TC.format_call(c.group(1), args)
        elif role == "tool":
            try:
                body = TC.dumps(json.loads(body))
            except ValueError:
                pass  # keep plain-text tool output as it is
        msgs.append({"role": role, "content": body})
    return msgs or None


def fit(tok, messages, block_size):
    """Longest prefix ending with an assistant turn that fits block_size (turn boundaries only)."""
    for end in range(len(messages), 0, -1):
        if messages[end - 1]["role"] != "assistant":
            continue
        try:
            inp, _ = tokenize_conversation(tok, messages[:end], block_size)
            return messages[:end], len(inp) + 1
        except ValueError:
            continue
    return None


def has_call(messages) -> bool:
    return any(m["role"] == "assistant" and TC.is_call(m["content"]) for m in messages)


def keep(tok, rows, source, block_size):
    """rows: (id, messages|None). Returns (kept, stats)."""
    kept, bad, nofit = [], 0, 0
    for rid, msgs in rows:
        if not msgs:
            bad += 1
            continue
        try:
            r = fit(tok, msgs, block_size)
        except ValueError:
            r = None
        if r is None:
            nofit += 1
            continue
        m, n = r
        kept.append({"id": rid, "source": source, "messages": m, "n_tokens": n, "tool_call": has_call(m)})
    return kept, {"rows": len(rows), "unparsed": bad, "no_fitting_prefix": nofit, "kept": len(kept)}


def fetch_hub(repo: str, filename: str, dest: str):
    from huggingface_hub import HfApi, hf_hub_download
    rev = HfApi().dataset_info(repo).sha
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=rev, local_dir=dest)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return path, {"repo": repo, "file": filename, "revision": rev, "sha256": h}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--glaive-train", type=int, default=30000)
    a = ap.parse_args(argv)
    import pyarrow.parquet as pq
    import prepare_sft_oasst1 as OA
    from shnu_llm.tokenizer import load_tokenizer
    os.makedirs(a.out, exist_ok=True)
    tok = load_tokenizer(a.tokenizer)
    stats = {"block_size": a.block_size, "tokenizer_sha256": hashlib.sha256(open(a.tokenizer, "rb").read()).hexdigest(),
             "sources": {}}
    split = {"train": [], "val": []}
    # oasst1: its own splits
    cols = ["message_id", "parent_id", "text", "role", "lang", "rank", "deleted", "review_result"]
    for sp in ("train", "val"):
        rows = pq.read_table(OA.fetch(sp, a.out), columns=cols).to_pylist()
        k, st = keep(tok, [(t["id"], t["messages"]) for t in OA.best_threads(rows)], "oasst1", a.block_size)
        split[sp] += k
        stats["sources"][f"oasst1_{sp}"] = {**st, "revision": OA.REVISION, "license": OA.LICENSE}
    # dolly
    path, meta = fetch_hub(DOLLY[0], DOLLY[1], a.out)
    rows = [json.loads(l) for l in open(path) if l.strip()]
    k, st = keep(tok, [(f"dolly-{i}", dolly_conversation(r)) for i, r in enumerate(rows)], "dolly", a.block_size)
    for e in k:
        split["val" if is_val(e["id"]) else "train"].append(e)
    stats["sources"]["dolly"] = {**st, **meta, "license": DOLLY[2]}
    # glaive: sample train by hash order before fitting (cheaper), all val candidates kept
    path, meta = fetch_hub(GLAIVE[0], GLAIVE[1], a.out)
    rows = json.load(open(path))
    ids = [f"glaive-{i}" for i in range(len(rows))]
    val_ids = [i for i, r in enumerate(ids) if is_val(r)]
    tr_ids = sorted((i for i, r in enumerate(ids) if not is_val(r)), key=lambda i: hkey(ids[i]))[:a.glaive_train]
    for sp, sel in (("val", val_ids), ("train", tr_ids)):
        k, st = keep(tok, [(ids[i], glaive_conversation(rows[i].get("system", ""), rows[i].get("chat", "")))
                           for i in sel], "glaive", a.block_size)
        split[sp] += k
        stats["sources"][f"glaive_{sp}"] = {**st, **meta, "license": GLAIVE[2]}
    for sp, ex in split.items():
        ex.sort(key=lambda e: e["id"])
        with open(os.path.join(a.out, f"{sp}.jsonl"), "w") as f:
            for e in ex:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        stats[sp] = {"n": len(ex), "tokens": sum(e["n_tokens"] for e in ex),
                     "tool_call_conversations": sum(e["tool_call"] for e in ex),
                     "by_source": {s: sum(e["source"] == s for e in ex) for s in ("oasst1", "dolly", "glaive")}}
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
