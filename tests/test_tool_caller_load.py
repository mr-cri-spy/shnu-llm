"""Loading the tool-call model behind /chat: base folder + LoRA adapter file, merged (open_model.load_tool_caller),
and the serve flags that pass it to the router."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import cli  # noqa: E402
from shnu_llm import open_model as OM  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402

TOOLS = [{"name": "get_weather", "description": "weather", "parameters": {"type": "object",
          "properties": {"city": {"type": "string"}}, "required": ["city"]}}]


def _tiny(tmp_path):
    tr = pytest.importorskip("transformers")
    import torch
    from test_exp016 import TEXTS
    from shnu_llm.tokenizer import train_tokenizer
    tpath = str(tmp_path / "tok.json")
    train_tokenizer(TEXTS * 5, 300, tpath)
    ht = tr.PreTrainedTokenizerFast(tokenizer_file=tpath, eos_token="<eos>", pad_token="<pad>", bos_token="<bos>")
    ht.chat_template = ("{% if tools %}TOOLS {{ tools | tojson }}\n{% endif %}{% for m in messages %}{{ m.role }}: "
                        "{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}")
    cfg = tr.Qwen2Config(vocab_size=len(ht), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
                         eos_token_id=ht.eos_token_id, pad_token_id=ht.pad_token_id)
    torch.manual_seed(0)
    m = tr.Qwen2ForCausalLM(cfg)
    base = tmp_path / "base"
    m.save_pretrained(base)
    ht.save_pretrained(base)
    return str(base), m


def _adapter(tmp_path, model, base_name, r=2):
    import copy

    import torch
    from shnu_llm import lora as LO
    w = copy.deepcopy(model)
    LO.apply_lora(w, ["q_proj", "v_proj"], r, 4, 0.0)
    torch.manual_seed(1)
    for n, p in w.named_parameters():
        if n.endswith("lora_B"):
            p.data.normal_(0, 0.5)
    path = str(tmp_path / "ad.pt")
    torch.save({"lora": LO.lora_state_dict(w), "config": {"target_modules": ["q_proj", "v_proj"], "r": r, "alpha": 4},
                "base": base_name}, path)
    return path, LO.merge_lora(w)


def test_load_merges_the_adapter(tmp_path):
    import torch
    base, m = _tiny(tmp_path)
    path, want = _adapter(tmp_path, m, base)
    tc = OM.load_tool_caller(base, adapter=path, label="t")
    got = dict(tc.model.named_parameters())
    for n, p in want.named_parameters():
        assert torch.allclose(got[n], p, atol=1e-6), n
    assert not torch.allclose(got["model.layers.0.self_attn.q_proj.weight"],
                              dict(m.named_parameters())["model.layers.0.self_attn.q_proj.weight"])
    msgs = [{"role": "system", "content": TC.system_prompt(TOOLS)}, {"role": "user", "content": "weather?"}]
    tc.max_new = 4
    assert isinstance(tc.decide(msgs), str) and tc.label == "t"


def test_load_refuses_wrong_adapters(tmp_path):
    import torch
    base, m = _tiny(tmp_path)
    path, _ = _adapter(tmp_path, m, "Someone/OtherModel")
    with pytest.raises(ValueError, match="trained on"):
        OM.load_tool_caller(base, adapter=path)
    ad = torch.load(path, weights_only=True)
    ad["base"] = base
    ad["lora"].pop(sorted(ad["lora"])[0])
    torch.save(ad, path)
    with pytest.raises(ValueError, match="do not match"):
        OM.load_tool_caller(base, adapter=path)
    torch.save({"weights": 1}, path)
    with pytest.raises(ValueError, match="not a LoRA adapter"):
        OM.load_tool_caller(base, adapter=path)


def test_serve_flags_pass_the_tool_caller(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "_bundle", lambda a: (None, "M", "T", None))
    monkeypatch.setattr(OM, "load_tool_caller", lambda base, **kw: seen.update(base=base, **kw) or type(
        "C", (), {"label": "tc"})())

    class _Srv:
        def serve_forever(self):
            raise KeyboardInterrupt

    import shnu_llm.server as S
    monkeypatch.setattr(S, "make_server", lambda *a, **kw: seen.update(caller=kw.get("tool_caller")) or _Srv())
    a = cli.build_parser().parse_args(["serve", "--tool-model", "Qwen/Qwen2.5-0.5B-Instruct", "--tool-model-revision",
                                       "abc", "--tool-adapter", "ad.pt"])
    assert a.fn(a) == 0
    assert seen["base"] == "Qwen/Qwen2.5-0.5B-Instruct" and seen["revision"] == "abc" and seen["adapter"] == "ad.pt"
    assert seen["caller"].label == "tc"
    b = cli.build_parser().parse_args(["serve", "--tool-adapter", "ad.pt"])
    with pytest.raises(SystemExit):
        b.fn(b)
