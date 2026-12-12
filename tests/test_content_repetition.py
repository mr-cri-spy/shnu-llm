import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from shnu_llm import content_repetition_metrics as crm


def test_no_repeats():
    m = crm("Alpha bravo charlie delta echo foxtrot.")
    assert m["content_word_rep"] == 0.0 and m["word_rep2"] == 0.0


def test_loop_detected():
    t = "The history of the United States is long. The history of the United States is long."
    m = crm(t)
    assert m["content_word_rep"] == 0.5          # history, united, states, long each repeat once
    assert m["word_rep2"] > 0.4


def test_paraphrased_loop_not_zero():
    # No repeated word 3-gram (what a no-repeat-3 ban guarantees), yet content words recur.
    t = "United States history matters. The United Kingdom history differs; States differ."
    m = crm(t)
    assert m["content_word_rep"] > 0.0


def test_stopwords_and_short_words_ignored():
    assert crm("this that with from the a an of")["content_word_rep"] == 0.0


def test_zlib_lower_for_repetitive_text():
    loop = crm("oil industry " * 20)["zlib_ratio"]
    varied = crm("Quick brown foxes jump over lazy dogs while seven wizards box nightly.")["zlib_ratio"]
    assert loop < varied


def test_empty():
    assert crm("") == {"content_word_rep": 0.0, "word_rep2": 0.0, "zlib_ratio": 1.0}
