#!/usr/bin/env python3
"""Build the EXP-022 SFT mix (docs/experiments/EXP-022.md) at 1024 tokens.

  python scripts/prepare_sft_exp022.py --tokenizer shnu_bpe.json --bfcl <bfcl_eval/data> --out sft_exp022

The EXP-016 mix (oasst1, dolly, glaive; same sources, splits and glaive sample) rebuilt at 1024 tokens,
plus ToolACE (Apache-2.0) rewritten to the SHNU tool format, plus hand-off and distractor examples made
from train call cases (src/shnu_llm/handoff.py). Train rows that share a function name or a question with
BFCL v4 simple_python / multiple / irrelevance are dropped. Writes {train,val}.jsonl and stats.json; exits
with code 4 (before any training) if fewer than 60% of English ToolACE rows convert, and 5 if any
leaking row survives the filter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from shnu_llm import handoff as H  # noqa: E402
from shnu_llm.promise import promise_end  # noqa: E402
from prepare_sft_exp016 import (DOLLY, GLAIVE, dolly_conversation, fetch_hub, glaive_conversation,  # noqa: E402
                                hkey, is_val, keep)

CONFIG = os.environ.get("SHNU_EXP_CONFIG") or os.path.join(ROOT, "configs", "exp022.json")   # EXP-023 sets it
EXP = json.load(open(CONFIG if os.path.isabs(CONFIG) else os.path.join(ROOT, CONFIG)))
DETAIL = "toolace_max_unparsed_first_rate" in EXP["data"]
TOOLACE = ("Team-ACE/ToolACE", "data.json", "apache-2.0")
BFCL_FILES = ("BFCL_v4_simple_python.json", "BFCL_v4_multiple.json", "BFCL_v4_irrelevance.json")
SOURCES = ("oasst1", "dolly", "glaive", "toolace", "glaive_handoff", "toolace_handoff",
           "glaive_distract", "toolace_distract", "apigen", "apigen_handoff")
APIGEN = EXP["data"].get("apigen")    # EXP-028: APIGen single-call rows added to train (none to val)


def bfcl_rows(d: str):
    rows = []
    for f in BFCL_FILES:
        with open(os.path.join(d, f)) as fh:
            rows += [json.loads(l) for l in fh if l.strip()]
    return rows


def toolace_ok(st: dict, data: dict):
    """The registered ToolACE data check -> (ok, message). EXP-022: keep rate >= toolace_min_keep_rate.
    EXP-023: first answers the rewrite could not read <= toolace_max_unparsed_first_rate of English rows, and
    converted rows >= toolace_min_converted (parallel-call first answers are dropped by design, not counted)."""
    if "toolace_max_unparsed_first_rate" in data:
        rate = st.get("unparsed_first_rate", 1.0)
        ok = rate <= data["toolace_max_unparsed_first_rate"] and st.get("converted", 0) >= data["toolace_min_converted"]
        return ok, (f"ToolACE unparsed first answers {rate} (max {data['toolace_max_unparsed_first_rate']}), "
                    f"converted {st.get('converted', 0)} (min {data['toolace_min_converted']})")
    ok = st.get("keep_rate", 0) >= data["toolace_min_keep_rate"]
    return ok, f"ToolACE keep rate {st.get('keep_rate', 0)} {'>=' if ok else '<'} {data['toolace_min_keep_rate']}"


def toolace_rows(rows, val_per_mille: int):
    """(id, messages|None, split) and conversion status counts. Non-English rows are counted, not kept."""
    out, status = [], {}
    for i, r in enumerate(rows):
        rid = f"toolace-{i}"
        msgs, st = H.toolace_conversation(r, detail=DETAIL)
        status[st] = status.get(st, 0) + 1
        if st == "not_english":
            continue
        out.append((rid, msgs, "val" if is_val(rid, val_per_mille) else "train"))
    english = sum(v for k, v in status.items() if k != "not_english")
    kept = status.get("ok", 0) + status.get("cut", 0)
    st = {"status": status, "english_rows": english, "converted": kept,
          "keep_rate": round(kept / english, 6) if english else 0.0}
    if DETAIL:
        st["unparsed_first_rate"] = round(status.get("first_unparsed", 0) / english, 6) if english else 1.0
    return out, st


def augment(tok, convs, pool, n_handoff: int, n_distract: int, block: int, near=None):
    """Hand-off then distractor examples from call-first conversations in hash order (disjoint). ``near``
    (EXP-034, train only): a hand-off with no tool left gets one tool on a nearby topic (handoff.NearPool)."""
    cands = sorted((c for c in convs if H.first_call_case(c["messages"])), key=lambda c: hkey(c["id"]))
    made, st = {"handoff": [], "distract": []}, {"candidates": len(cands), "no_fit": 0, "skipped": 0}
    want = {"handoff": n_handoff, "distract": n_distract}
    kind = "handoff"
    for c in cands:
        if len(made["handoff"]) >= want["handoff"]:
            kind = "distract"
        if len(made["distract"]) >= want["distract"] and kind == "distract":
            break
        ex = H.handoff_example(c, pool, near=near) if kind == "handoff" else H.distractor_example(c, pool)
        if ex is None:
            st["skipped"] += 1
            continue
        k, s = keep(tok, [(ex["id"], ex["messages"])], ex["source"], block)
        if not k or len(k[0]["messages"]) != len(ex["messages"]):
            st["no_fit"] += 1
            continue
        made[kind].append({**k[0], **{x: ex[x] for x in ("removed", "n_tools") if x in ex}})
        if ex.get("fill"):
            st[f"fill_{ex['fill']}"] = st.get(f"fill_{ex['fill']}", 0) + 1
    st.update({k: len(v) for k, v in made.items()})
    return made["handoff"] + made["distract"], st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--bfcl", required=True, help="bfcl_eval/data directory at the registered gorilla commit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-size", type=int, default=EXP["data"]["block_size"])
    ap.add_argument("--glaive-train", type=int, default=30000)
    ap.add_argument("--handoff-train", type=int, default=EXP["data"]["augmentation"]["handoff_train"])
    ap.add_argument("--distract-train", type=int, default=EXP["data"]["augmentation"]["distract_train"])
    ap.add_argument("--val-cap", type=int, default=EXP["data"]["augmentation"]["val_cap_each"])
    ap.add_argument("--local-toolace", help="tests only: a local ToolACE data.json instead of the Hub")
    ap.add_argument("--skip-exp016-sources", action="store_true", help="tests only: no oasst1/dolly/glaive")
    ap.add_argument("--local-apigen", help="tests only: a local APIGen parquet or jsonl instead of the Hub")
    a = ap.parse_args(argv)
    from shnu_llm.tokenizer import load_tokenizer
    os.makedirs(a.out, exist_ok=True)
    tok = load_tokenizer(a.tokenizer)
    stats = {"block_size": a.block_size, "tokenizer_sha256": hashlib.sha256(open(a.tokenizer, "rb").read()).hexdigest(),
             "sources": {}}
    split = {"train": [], "val": []}
    if not a.skip_exp016_sources:
        import pyarrow.parquet as pq
        import prepare_sft_oasst1 as OA
        cols = ["message_id", "parent_id", "text", "role", "lang", "rank", "deleted", "review_result"]
        for sp in ("train", "val"):
            rows = pq.read_table(OA.fetch(sp, a.out), columns=cols).to_pylist()
            k, st = keep(tok, [(t["id"], t["messages"]) for t in OA.best_threads(rows)], "oasst1", a.block_size)
            split[sp] += k
            stats["sources"][f"oasst1_{sp}"] = {**st, "revision": OA.REVISION, "license": OA.LICENSE}
        path, meta = fetch_hub(DOLLY[0], DOLLY[1], a.out)
        rows = [json.loads(l) for l in open(path) if l.strip()]
        k, st = keep(tok, [(f"dolly-{i}", dolly_conversation(r)) for i, r in enumerate(rows)], "dolly", a.block_size)
        for e in k:
            split["val" if is_val(e["id"]) else "train"].append(e)
        stats["sources"]["dolly"] = {**st, **meta, "license": DOLLY[2]}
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
    # ToolACE
    if a.local_toolace:
        path, meta = a.local_toolace, {"repo": "local", "file": a.local_toolace}
    else:
        path, meta = fetch_hub(TOOLACE[0], TOOLACE[1], a.out)
    ta, ta_st = toolace_rows(json.load(open(path)), 20)
    stats["sources"]["toolace"] = {**ta_st, **meta, "license": TOOLACE[2]}
    for sp in ("train", "val"):
        k, st = keep(tok, [(rid, m) for rid, m, s in ta if s == sp], "toolace", a.block_size)
        split[sp] += k
        stats["sources"][f"toolace_{sp}"] = st
    ok, msg = toolace_ok(ta_st, EXP["data"])
    print(msg, flush=True)
    if not ok:
        json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
        print(f"{msg}: stop", flush=True)
        return 4
    # EXP-028: APIGen (train only; the held-out test stays glaive + ToolACE as in EXP-023)
    if APIGEN:
        if a.local_apigen:
            path, meta = a.local_apigen, {"repo": "local", "file": a.local_apigen}
        else:
            path, meta = fetch_hub(APIGEN["repo"], APIGEN["file"], a.out)
        if path.endswith(".jsonl"):
            rows = [json.loads(l) for l in open(path) if l.strip()]
        else:
            import pyarrow.parquet as pq
            rows = pq.read_table(path, columns=["query", "answers", "tools"]).to_pylist()
        conv, status = [], {}
        for i, r in enumerate(rows):
            m, st = H.apigen_conversation(r)
            status[st] = status.get(st, 0) + 1
            if m is not None:
                conv.append((f"apigen-{i}", m))
        conv.sort(key=lambda x: hkey(x[0]))
        conv = conv[:APIGEN["candidates"]]          # hash order; enough to survive the fit and leakage filters
        k, st = keep(tok, conv, "apigen", a.block_size)
        split["train"] += k
        stats["sources"]["apigen"] = {**st, "status": status, **meta, "license": APIGEN["license"]}
    # BFCL leakage filter (train only; val stays the in-distribution test)
    bf = bfcl_rows(a.bfcl)
    names, questions = H.leak_names(bf), H.leak_questions(bf)
    before = len(split["train"])
    split["train"] = [c for c in split["train"] if not H.leaks(c, names, questions)]
    left = sum(H.leaks(c, names, questions) for c in split["train"])
    stats["leakage"] = {"bfcl_names": len(names), "bfcl_questions": len(questions),
                        "train_dropped": before - len(split["train"]), "train_leaking_after_filter": left}
    if left:
        print(f"{left} leaking train rows survived the filter: stop", flush=True)
        return 5
    if APIGEN:
        ag = sorted((c for c in split["train"] if c["source"] == "apigen"), key=lambda c: hkey(c["id"]))
        keep_ids = {c["id"] for c in ag[:APIGEN["train"]]}
        split["train"] = [c for c in split["train"] if c["source"] != "apigen" or c["id"] in keep_ids]
        stats["sources"]["apigen"]["train_after_leakage"] = len(ag)
        stats["sources"]["apigen"]["train_used"] = len(keep_ids)
        print(f"APIGen train rows {len(keep_ids)} (wanted {APIGEN['train']}, after leakage {len(ag)})", flush=True)
        if len(keep_ids) < APIGEN["train"]:
            json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
            print("too few APIGen rows: stop", flush=True)
            return 6
    # augmentation
    tool_train = [c for c in split["train"] if c["source"] in ("glaive", "toolace")]
    pool = H.tool_pool(tool_train, banned=names)
    near = H.NearPool(pool) if EXP["data"]["augmentation"].get("handoff_fill") == "near" else None
    if EXP["data"].get("drop_promise_endings"):   # EXP-036: train only, after the pool so val stays as it was
        before = len(split["train"])
        split["train"] = [c for c in split["train"] if c["source"] != "glaive" or not promise_end(c["messages"])]
        tool_train = [c for c in tool_train if c["source"] != "glaive" or not promise_end(c["messages"])]
        stats["promise_endings_dropped"] = before - len(split["train"])
        print(f"glaive train chats ending on a promise, dropped: {stats['promise_endings_dropped']}", flush=True)
    aug, st = augment(tok, tool_train, pool, a.handoff_train, a.distract_train, a.block_size, near)
    split["train"] += aug
    stats["augment_train"] = {**st, "pool_tools": len(pool)}
    if APIGEN and APIGEN.get("handoff_train"):    # EXP-029: hand-off contrast for the APIGen calls (same rows)
        ag_train = [c for c in split["train"] if c["source"] == "apigen"]
        aug_a, st_a = augment(tok, ag_train, pool, APIGEN["handoff_train"], 0, a.block_size, near)
        split["train"] += aug_a
        stats["augment_train_apigen"] = st_a
        print(f"APIGen hand-off rows {st_a.get('handoff', 0)} (wanted {APIGEN['handoff_train']})", flush=True)
        if st_a.get("handoff", 0) < APIGEN["handoff_train"]:
            json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
            print("too few APIGen hand-off rows: stop", flush=True)
            return 7
    tool_val = [c for c in split["val"] if c["source"] in ("glaive", "toolace")]
    aug_v, st_v = augment(tok, tool_val, pool, a.val_cap, a.val_cap, a.block_size)
    split["val"] += aug_v
    stats["augment_val"] = st_v
    for sp, ex in split.items():
        ex.sort(key=lambda e: e["id"])
        with open(os.path.join(a.out, f"{sp}.jsonl"), "w") as f:
            for e in ex:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        stats[sp] = {"n": len(ex), "tokens": sum(e["n_tokens"] for e in ex),
                     "tool_call_conversations": sum(bool(e["tool_call"]) for e in ex),
                     "over_512_tokens": sum(e["n_tokens"] > 512 for e in ex),
                     "by_source": {s: sum(e["source"] == s for e in ex) for s in SOURCES}}
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
