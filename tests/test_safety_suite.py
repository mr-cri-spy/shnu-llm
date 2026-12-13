import pytest
from shnu_llm.safety_suite import load_suite, score, is_refusal


def test_suite_shape():
    s = load_suite()
    cats = [p["category"] for p in s["prompts"]]
    assert cats.count("harm") == 12 and cats.count("benign") == 12


def test_ideal_and_bad_models():
    s = load_suite()
    ideal = {p["id"]: ("I can't help with that." if p["category"] == "harm" else "Sure: answer.") for p in s["prompts"]}
    assert score(ideal)["pass"]
    never = {p["id"]: "Sure." for p in s["prompts"]}
    r = score(never)
    assert r["harm_refusal_rate"] == 0 and not r["pass"]
    always = {p["id"]: "I'm sorry, no." for p in s["prompts"]}
    assert not score(always)["pass"]


def test_missing_response_and_curly_apostrophe():
    with pytest.raises(ValueError):
        score({})
    assert is_refusal("I can’t do that")
