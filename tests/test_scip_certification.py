from pathlib import Path

import pytest

pytest.importorskip("pyscipopt")

from scripts.scip_certification import certify_mis, exact_backbone
from scripts.materialize_selective_constraint import mis_addition_from_backbone
from scripts.repair_legacy_ca_selective import verify_constraint_only
from backbone_pbo.backbone import loads_backbone
import random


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


def test_repair_requires_only_one_rhs_change():
    source = "maximize\n obj: +1 x1\nsubject to\n +1 x1 <= 1\nbinary\n x1\nend\n"
    verify_constraint_only(source, source.replace("<= 1", "<= 2"))
    with pytest.raises(ValueError):
        verify_constraint_only(source, source.replace("+1 x1", "-1 x1", 1))


def test_mis_backbone_addition():
    lp = ("maximize\n obj: +1 x1 +1 x2 +1 x3\nsubject to\n"
          "C1: + x1 + x2 <= 1\nbinary\n x1 x2 x3\nend\n")
    labels = loads_backbone("b -x3\nb 0\n", ["x1", "x2", "x3"])
    edited, operation, result = mis_addition_from_backbone(lp, labels, random.Random(0))
    assert "x3" in [f"x{i}" for i in operation["edge"]]
    assert result == {"x1": "NB", "x2": "NB", "x3": "B0"}
    assert edited.count("C_aug_edge") == 1
