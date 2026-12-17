#!/usr/bin/env python3
"""Run EXP-013 (configs/exp013.json): the Indic token tax. CPU only, no training.

  python scripts/run_exp013.py --tokenizer shnu_bpe.json --out runs/exp013/result.json \
      [--ref-tokenizer gpt2_tokenizer.json] [--cache runs/exp013/cache]

Fetches the registered Wikipedia and Hinglish rows (Hugging Face datasets-server), counts tokens
and whitespace words, and applies gates G0-G2. Text is cached as JSON so a rerun is offline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm.tokenizer import load_tokenizer  # noqa: E402

ROWS_API = "https://datasets-server.huggingface.co/rows"
LANGS = ["en", "hi", "bn", "mr", "ta", "te"]
N_ARTICLES, ARTICLE_CHARS, N_PAIRS, PAGE = 300, 2000, 2000, 100


def _rows(dataset, config, offset, length):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": "train",
                                "offset": offset, "length": length})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{ROWS_API}?{q}", timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception:  # transient API errors: back off and retry
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def fetch(cache):
    path = os.path.join(cache, "texts.json")
    if os.path.exists(path):
        return json.load(open(path))
    data = {"wikipedia": {}, "pairs": []}
    for lang in LANGS:
        rows = []
        for off in range(0, N_ARTICLES, PAGE):
            rows += _rows("wikimedia/wikipedia", f"20231101.{lang}", off, PAGE)
        data["wikipedia"][lang] = [r["text"][:ARTICLE_CHARS] for r in rows]
    for off in range(0, N_PAIRS, PAGE):
        for r in _rows("findnitai/english-to-hinglish", "default", off, PAGE):
            t = r["translation"]
            if (t.get("en") or "").strip() and (t.get("hi_ng") or "").strip():
                data["pairs"].append([t["en"].strip(), t["hi_ng"].strip()])
    os.makedirs(cache, exist_ok=True)
    json.dump(data, open(path, "w"), ensure_ascii=False)
    return data


def n_tokens(tok, texts):
    return sum(len(e.ids) for e in tok.encode_batch(list(texts)))


def measure(tok, data):
    wiki = {}
    for lang, texts in data["wikipedia"].items():
        t, w, c = n_tokens(tok, texts), sum(len(x.split()) for x in texts), sum(len(x) for x in texts)
        wiki[lang] = {"articles": len(texts), "tokens": t, "words": w, "chars": c,
                      "fertility": round(t / w, 4), "chars_per_token": round(c / t, 4)}
    for lang in wiki:
        wiki[lang]["fertility_ratio"] = round(wiki[lang]["fertility"] / wiki["en"]["fertility"], 4)
    en, hg = [p[0] for p in data["pairs"]], [p[1] for p in data["pairs"]]
    te, th = n_tokens(tok, en), n_tokens(tok, hg)
    pairs = {"pairs": len(en), "tokens_en": te, "tokens_hinglish": th,
             "words_en": sum(len(x.split()) for x in en), "words_hinglish": sum(len(x.split()) for x in hg),
             "paired_ratio": round(th / te, 4)}
    return {"wikipedia": wiki, "hinglish": pairs}


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def gates(res, exp, tok_ok):
    g, m = exp["gates"], res["shnu"]
    counts_ok = all(v["articles"] == N_ARTICLES and v["tokens"] > 0 and v["words"] > 0
                    for v in m["wikipedia"].values()) and m["hinglish"]["pairs"] >= 1500
    g0 = bool(tok_ok and counts_ok)
    g1 = m["wikipedia"]["hi"]["fertility_ratio"] >= g["G1_min_hindi_fertility_ratio"]
    g2 = m["hinglish"]["paired_ratio"] >= g["G2_min_hinglish_paired_ratio"]
    return {"G0": g0, "G1": g1, "G2": g2, "PASS": g0 and g1 and g2}


def run(args, exp=None):
    exp = exp or json.load(open(os.path.join(ROOT, "configs", "exp013.json")))
    want = exp["tokenizers"]["shnu"].split("sha256 ")[1].split()[0]
    got = sha256_file(args.tokenizer)
    data = fetch(args.cache)
    res = {"experiment": "EXP-013", "tokenizer_sha256": got, "tokenizer_sha256_ok": got == want,
           "text_sha256": hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
           "shnu": measure(load_tokenizer(args.tokenizer), data)}
    if args.ref_tokenizer:
        res["reference_gpt2"] = measure(load_tokenizer(args.ref_tokenizer), data)
    res["gates"] = gates(res, exp, res["tokenizer_sha256_ok"] or args.allow_any_tokenizer)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res["gates"]))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ref-tokenizer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=os.path.join(ROOT, "runs", "exp013", "cache"))
    ap.add_argument("--allow-any-tokenizer", action="store_true", help="tests only: skip the sha256 check in G0")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
