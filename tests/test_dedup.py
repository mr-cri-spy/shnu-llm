from shnu_llm.data import dedup_paragraphs

A = "This is a sufficiently long paragraph that appears twice in the corpus."
B = "Another distinct and sufficiently long paragraph for the corpus here."


def test_removes_cross_record_duplicates_keeps_first():
    kept, st = dedup_paragraphs([A + "\n\n" + B, B + "\n\n" + A, "tail " * 12])
    assert kept[0] == A + "\n\n" + B
    assert len(kept) == 2 and kept[1].startswith("tail")
    assert st["removed_dup_paragraphs"] == 2 and st["records_dropped"] == 1


def test_short_paragraphs_kept_and_idempotent_deterministic():
    recs = ["= Heading =\n\n" + A, "= Heading =\n\n" + B]
    kept, st = dedup_paragraphs(recs)
    assert kept == recs and st["removed_dup_paragraphs"] == 0
    k1, _ = dedup_paragraphs([A, A, B])
    k2, s2 = dedup_paragraphs(k1)
    assert k1 == k2 == [A, B] and s2["removed_dup_paragraphs"] == 0


def test_within_record_duplicate():
    kept, st = dedup_paragraphs([A + "\n\n" + A])
    assert kept == [A] and st["removed_dup_chars"] == len(A)
