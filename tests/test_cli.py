import json
import os
import sys
from dataclasses import asdict

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from shnu_llm import cli


@pytest.fixture()
def cfgfile(bundle, tmp_path):
    d, cfg, _ = bundle
    p = tmp_path / "cfg.json"
    json.dump(asdict(cfg), open(p, "w"))
    return str(p)


def test_help_exits_zero():
    for argv in (["--help"], ["info", "--help"], ["generate", "--help"], ["eval", "--help"]):
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert e.value.code == 0


def test_info_with_bundle(bundle, cfgfile, capsys):
    d, cfg, _ = bundle
    assert cli.main(["info", "--config", cfgfile, "--bundle", d]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["bundle"]["verified"] and out["expected_params"] > 0


def test_generate_cache_matches_plain_greedy(bundle, cfgfile, capsys):
    d, _, _ = bundle
    base = ["generate", "--config", cfgfile, "--bundle", d, "--prompt", "the quick",
            "--max-new-tokens", "12", "--temperature", "0"]
    cli.main(base); a = capsys.readouterr().out
    cli.main(base + ["--use-cache"]); b = capsys.readouterr().out
    assert a == b and a.strip()


def test_eval_runs(bundle, cfgfile, tmp_path, capsys):
    d, _, _ = bundle
    pf = tmp_path / "p.json"
    json.dump({"prompts": ["the quick", "a fox"], "max_new_tokens": 10}, open(pf, "w"))
    assert cli.main(["eval", "--config", cfgfile, "--bundle", d, "--prompts", str(pf)]) == 0
    assert json.loads(capsys.readouterr().out)["n_prompts"] == 2


def test_generate_refuses_tampered_bundle(bundle, cfgfile):
    d, _, _ = bundle
    open(os.path.join(d, "tokenizer", "shnu_bpe.json"), "a").write(" ")
    with pytest.raises(SystemExit, match="refusing to load"):
        cli.main(["generate", "--config", cfgfile, "--bundle", d, "--prompt", "x"])


def test_generate_default_repetition_penalty():
    from shnu_llm.cli import build_parser
    a = build_parser().parse_args(["generate", "--bundle", "x", "--prompt", "hi"])
    assert a.repetition_penalty == 1.2


def test_bundle_roundtrip_and_refusals(bundle, cfgfile, tmp_path, capsys):
    d, cfg, _ = bundle
    out = str(tmp_path / "new")
    ck = os.path.join(d, "checkpoints", "checkpoint_latest.pt")
    tk = os.path.join(d, "tokenizer", "shnu_bpe.json")
    assert cli.main(["bundle", "--checkpoint-file", ck, "--tokenizer", tk, "--out", out]) == 0
    capsys.readouterr()
    assert cli.main(["info", "--config", cfgfile, "--bundle", out]) == 0        # verifies
    with pytest.raises(SystemExit):                                              # no silent overwrite
        cli.main(["bundle", "--checkpoint-file", ck, "--tokenizer", tk, "--out", out])
    bad = tmp_path / "junk.pt"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(SystemExit):
        cli.main(["bundle", "--checkpoint-file", str(bad), "--tokenizer", tk, "--out", str(tmp_path / "x")])
    assert not os.path.exists(tmp_path / "x" / "MANIFEST.json")
    with pytest.raises(SystemExit):
        cli.main(["bundle", "--checkpoint-file", "/nonexistent.pt", "--tokenizer", tk, "--out", str(tmp_path / "y")])
