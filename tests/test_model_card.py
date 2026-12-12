import os

CARD = open(os.path.join(os.path.dirname(__file__), "..", "MODEL_CARD.md")).read()


def test_required_sections_and_disclaimer():
    for h in ("## Model details", "## Intended use", "## Training data and licences",
              "## Metrics", "## Limitations and risks"):
        assert h in CARD
    assert "Research model, not an assistant" in CARD


def test_every_metric_has_a_source_and_licences_named():
    assert "docs/EVALUATION_v0.2.0.md" in CARD and "CUMULATIVE_PROGRESS" in CARD
    assert "CC BY-SA 3.0" in CARD and "ODC-By" in CARD
    for n in ("3.175354", "23.9353", "1.040343", "0.0963"):
        assert n in CARD
