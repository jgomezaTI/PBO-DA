import random
import re

import pytest

from backbone_pbo.io.lp import invert_lp
from scripts.materialize_perturbation import perturb_mis_edge_text


@pytest.mark.parametrize("heading", ["Subject To", "subject to"])
def test_selective_substitution_changes_coefficients_and_rhs(heading):
    source = (
        "maximize\nOBJ: + 1 x1 + 2 x2 - 3 x3\n"
        f"{heading}\n"
        "C1: + x1 - 2 x2 + x3 <= 1\n"
        "+1 x1 +1 x2 >= 1\n"
        "binary\nx1 x2 x3\nend\n"
    )
    result = invert_lp(source, {"x1", "x3"})
    assert "-1 x1" in result
    assert "+3 x3" in result
    assert re.search(r"C1:.*-1 x1.*-2 x2.*-1 x3\s+<= -1", result)
    assert re.search(r"-1 x1.*\+1 x2\s+>= 0", result)
    assert "binary\nx1 x2 x3" in result


def test_unsupported_constraint_fails_instead_of_silently_flipping_labels():
    with pytest.raises(ValueError, match="Unsupported"):
        invert_lp("minimize\n+1 x1\nsubject to\n+1 x1\n <= 1\nbinary\nx1\nend", {"x1"})


def test_mis_constraint_edit_adds_or_removes_one_edge():
    source = (
        "maximize\nOBJ: +1 x1 +1 x2 +1 x3\nsubject to\n"
        "C1: + x1 + x2 <= 1\nC2: + x2 + x3 <= 1\n"
        "binary\nx1 x2 x3\nend\n"
    )
    for seed in range(10):
        edited, operation = perturb_mis_edge_text(source, random.Random(seed))
        def edges(s):
            return {tuple(sorted(x)) for x in re.findall(r"\+ (x\d+) \+ (x\d+) <= 1", s)}
        assert len(edges(source) ^ edges(edited)) == 1
        assert operation["operation"] in {"add_edge", "remove_edge"}
