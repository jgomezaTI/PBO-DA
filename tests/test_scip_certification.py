from pathlib import Path

import pytest

pytest.importorskip("pyscipopt")

from scripts.scip_certification import certify_mis, exact_backbone


def test_exact_backbone_and_edge_certificate(tmp_path: Path):
    source = tmp_path / "source.lp"
    candidate = tmp_path / "candidate.lp"
    backbone = tmp_path / "source.backbone"
    lp = (
        "maximize\n obj: + 1 x1 + 1 x2 + 1 x3\nSubject To\n"
        " c1: + 1 x1 + 1 x2 <= 1\nBinary\n x1 x2 x3\nEnd\n"
    )
    source.write_text(lp)
    backbone.write_text("b x3\nb 0\n")
    assert exact_backbone(source) == {"x1": "NB", "x2": "NB", "x3": "B1"}
    candidate.write_text(lp.replace("Binary", " c2: + 1 x1 + 1 x3 <= 1\nBinary"))
    assert certify_mis(candidate, source, backbone, (1, 3), "add_edge") is None
    candidate.write_text(lp.replace("Binary", " c2: + 1 x1 + 1 x2 <= 1\nBinary"))
    assert certify_mis(candidate, source, backbone, (1, 2), "add_edge") == {
        "x1": "NB", "x2": "NB", "x3": "B1"
    }
