#!/usr/bin/env python3
"""Post-hoc diagnostic: greedy generation with the EOS token banned, so both models must write
the full max_new_tokens. Tests whether v0.2.0's low repetition comes from stopping early.
Usage: python scripts/eos_banned_greedy.py <dir with run/tokenizer, v020/checkpoints, exp001/>"""
import json, os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S
K = sys.argv[1]
spec = json.load(open("evaluation/eval_prompts.json"))
cfg = S.ShnuConfig(**json.load(open("configs/v0.2.json"))); cfg.seed = spec.get("seed", cfg.seed)
tok = S.load_tokenizer(f"{K}/run/tokenizer/shnu_bpe.json"); cfg.vocab_size = tok.get_vocab_size()
res = {}
for label, ck in (("v0.2.0", f"{K}/v020/checkpoints/checkpoint_latest.pt"), ("EXP-001", f"{K}/exp001/checkpoint_latest.pt")):
    S.set_seed(cfg.seed); m = S.ShnuLM(cfg); m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"]); m.eval()
    eos = tok.token_to_id("<eos>"); vals = []; texts = []
    for p in spec["prompts"]:
        ids = tok.encode(p).ids
        x = torch.tensor([ids])
        with torch.no_grad():
            for _ in range(spec.get("max_new_tokens", 80)):
                lg = m(x[:, -cfg.block_size:])[0][:, -1, :]
                lg[:, eos] = -float("inf")          # EOS banned: force a full-length continuation
                x = torch.cat([x, lg.argmax(-1, keepdim=True)], 1)
        t = tok.decode(x[0].tolist()); texts.append(t)
        vals.append(S.content_repetition_metrics(t)["content_word_rep"])
    res[label] = {"content_word_rep_eos_banned": round(sum(vals)/len(vals), 4), "sample": texts[0][:260]}
print(json.dumps(res, indent=1))
json.dump(res, open("evaluation/results/exp003/eos_banned_greedy.json", "w"), indent=2)
