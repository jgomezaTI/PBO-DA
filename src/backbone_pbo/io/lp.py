"""Small reader/writer helpers for the linear LP files used by MVC-easy."""

from __future__ import annotations

import re
from collections.abc import Iterable

_TERM = re.compile(
    r"(?P<sign>[+-])\s*(?:(?P<coef>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+)?"
    r"(?P<var>[A-Za-z_]\w*)"
)
_REL = re.compile(r"^(?P<lhs>.*?)(?P<op>>=|<=|=)\s*(?P<rhs>[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$")


def _transform_expression(text: str, selected: set[str]) -> tuple[str, float]:
    """Flip selected binary variables and return expression plus constant shift."""
    parts: list[str] = []
    shift = 0.0
    position = 0
    for match in _TERM.finditer(text):
        parts.append(text[position : match.start()])
        coefficient = float(match.group("coef") or 1)
        if match.group("sign") == "-":
            coefficient = -coefficient
        if match.group("var") in selected:
            shift += coefficient
            coefficient = -coefficient
        sign = "+" if coefficient >= 0 else "-"
        parts.append(f" {sign}{abs(coefficient):.15g} {match.group('var')}")
        position = match.end()
    parts.append(text[position:])
    return "".join(parts), shift


def invert_lp(content: str, variables: Iterable[str] | None = None) -> str:
    """Apply x=1-y to a SCIP/CPLEX linear LP file.

    The transformation preserves the LP syntax and binary bounds. Constraints
    receive the required RHS shift; the objective's constant shift is omitted,
    which is valid for optimization and does not affect the argmin.
    """
    lines = content.splitlines()
    names = set(re.findall(r"\b(?:v|x)\d+\b", content) if variables is None else variables)
    output: list[str] = []
    section = ""
    observed: set[str] = set()
    for raw in lines:
        stripped = raw.strip()
        header = stripped.lower()
        if header in {"minimize", "maximize", "subject to", "bounds", "binary", "binaries", "generals", "end"}:
            section = header
            output.append(raw)
            continue
        if section in {"minimize", "maximize"} and stripped and not stripped.startswith("\\"):
            observed.update(m.group("var") for m in _TERM.finditer(raw))
            transformed, _ = _transform_expression(raw, names)
            output.append(transformed)
            continue
        if section == "subject to" and stripped and not stripped.startswith("\\"):
            prefix, body = raw.split(":", 1) if ":" in raw else ("", raw)
            prefix = prefix + ":" if prefix else ""
            relation = _REL.match(body)
            if relation is None:
                raise ValueError(f"Unsupported multiline or non-linear LP constraint: {raw[:100]}")
            observed.update(m.group("var") for m in _TERM.finditer(relation.group("lhs")))
            lhs, shift = _transform_expression(relation.group("lhs"), names)
            rhs = float(relation.group("rhs")) - shift
            output.append(f"{prefix}{lhs} {relation.group('op')} {rhs:.15g}")
            continue
        output.append(raw)
    if names - observed:
        raise ValueError(f"Selected variables were not transformed: {sorted(names - observed)[:5]}")
    return "\n".join(output) + "\n"
