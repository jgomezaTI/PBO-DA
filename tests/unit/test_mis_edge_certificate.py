import os

import pytest

from scripts.materialize_selective_constraint import certify_mis_edge


@pytest.mark.gurobi
@pytest.mark.skipif(os.environ.get("PBO_RUN_GUROBI_UNIT") != "1",
                    reason="Requires a Gurobi license")
def test_added_edge_cannot_remove_any_source_optimum(tmp_path, monkeypatch):
    monkeypatch.setenv("PBO_GUROBI_LOG_DIR", str(tmp_path))
    original = tmp_path / "source.lp"
    edited = tmp_path / "edited.lp"
    backbone = tmp_path / "source.backbone"
    source = (
        "Maximize\n obj: +1 x1 +1 x2 +1 x3 +1 x4\nSubject To\n"
        " c1: +1 x1 +1 x2 <= 1\n c2: +1 x2 +1 x3 <= 1\n"
        " c3: +1 x3 +1 x4 <= 1\n c4: +1 x4 +1 x1 <= 1\n"
        "Binary\n x1 x2 x3 x4\nEnd\n"
    )
    original.write_text(source, encoding="ascii")
    edited.write_text(source.replace("Binary", " c5: +1 x1 +1 x3 <= 1\nBinary"), encoding="ascii")
    backbone.write_text("nb x1\nnb x2\nnb x3\nnb x4\nb 0\n", encoding="ascii")
    # Both graphs have optimum 2, but the edit removes one optimum.
    assert certify_mis_edge(edited, original, backbone, (1, 3), "add_edge") is None
    assert certify_mis_edge(original, edited, backbone, (1, 3), "remove_edge") is None


@pytest.mark.gurobi
@pytest.mark.skipif(os.environ.get("PBO_RUN_GUROBI_UNIT") != "1",
                    reason="Requires a Gurobi license")
def test_edge_edit_preserving_all_optima_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setenv("PBO_GUROBI_LOG_DIR", str(tmp_path))
    original, edited = tmp_path / "source.lp", tmp_path / "edited.lp"
    backbone = tmp_path / "source.backbone"
    source = (
        "Maximize\n obj: +1 x1 +1 x2 +1 x3 +1 x4 +1 x5\nSubject To\n"
        " c1: +1 x1 +1 x2 <= 1\n c2: +1 x1 +1 x3 <= 1\n"
        " c3: +1 x1 +1 x4 <= 1\nBinary\n x1 x2 x3 x4 x5\nEnd\n"
    )
    original.write_text(source, encoding="ascii")
    edited.write_text(source.replace("Binary", " c4: +1 x1 +1 x5 <= 1\nBinary"), encoding="ascii")
    backbone.write_text("b -x1\nb x2\nb x3\nb x4\nb x5\nb 0\n", encoding="ascii")
    assert certify_mis_edge(edited, original, backbone, (1, 5), "add_edge")["x1"] == "B0"
    assert certify_mis_edge(original, edited, backbone, (1, 5), "remove_edge")["x1"] == "B0"
