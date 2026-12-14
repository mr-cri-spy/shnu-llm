"""EXP-008 section-3 pre-run measurement: the counting logic (scripts/exp008_premeasure.py).

The real measurement needs the WikiText-103 download; these tests pin the logic on synthetic data,
including the structural reason EXP-008 is VOID: when every record is a single paragraph,
clean_records' exact record dedup already removes everything dedup_paragraphs would.
"""
import importlib.util
import os

HERE = os.path.dirname(__file__)
spec = importlib.util.spec_from_file_location(
    "exp008_premeasure", os.path.join(HERE, "..", "scripts", "exp008_premeasure.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

LONG_A = " " + "Alpha paragraph text that is long enough to be deduplicated by both passes. " * 2 + "\n"
LONG_B = " " + "Beta paragraph text, also comfortably longer than sixty-four characters in total. " + "\n"


def test_single_paragraph_records_make_dedup_a_no_op():
    raw = [LONG_A, LONG_B, LONG_A, " = Heading = \n"]          # WikiText-style rows
    r = M.measure(raw)
    assert r["clean_records_stats"]["removed_dup"] == 1          # record-level dedup catches it
    assert r["clean_records_stats"]["removed_short"] == 1        # heading < 64 chars
    assert r["records_with_multiple_paragraphs"] == 0
    assert r["dedup_paragraphs_stats"]["removed_dup_paragraphs"] == 0   # => VOID
    assert r["distinct_duplicated_paragraphs"] == 0


def test_measurement_detects_cross_record_paragraph_duplicates():
    shared = "This shared paragraph is long enough to count as a duplicate paragraph."
    raw = [f"Intro one is long enough to pass the record filter easily.\n\n{shared}",
           f"Intro two is different but also long enough to pass the filter.\n\n{shared}"]
    r = M.measure(raw)
    assert r["clean_records_stats"]["removed_dup"] == 0          # records differ
    assert r["records_with_multiple_paragraphs"] == 2
    assert r["dedup_paragraphs_stats"]["removed_dup_paragraphs"] == 1
    assert r["distinct_duplicated_paragraphs"] == 1
    assert r["duplicate_examples"][0]["count"] == 2


def test_recorded_measurement_is_void():
    import json
    p = os.path.join(HERE, "..", "evaluation", "results", "exp008", "premeasure.json")
    d = json.load(open(p))
    assert d["dedup_paragraphs_stats"]["removed_dup_paragraphs"] == 0
    assert d["void_per_registration"] is True
    assert d["records_with_multiple_paragraphs"] == 0


def test_measured_corpus_is_the_v020_raw_corpus():
    """The rebuilt raw text hash matches the v0.2.0 dataset hash pinned in scripts/train_v0_2.py."""
    import json
    spec2 = importlib.util.spec_from_file_location(
        "train_v0_2", os.path.join(HERE, "..", "scripts", "train_v0_2.py"))
    T = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(T)
    d = json.load(open(os.path.join(HERE, "..", "evaluation", "results", "exp008", "premeasure.json")))
    assert d["raw_text_sha256"].startswith(T.EXPECTED["dataset_sha256_prefix"])
