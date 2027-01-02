"""Exact binary optimization certificates using the open-source SCIP solver."""
from __future__ import annotations

import os
from pathlib import Path

from backbone_pbo.backbone import loads_backbone


def load_model(path: Path, suffix: str):
    from pyscipopt import Model

    model = Model()
    model.hideOutput()
    model.setRealParam("limits/gap", 0.0)
    model.setRealParam("limits/absgap", 0.0)
    model.setIntParam("parallel/maxnthreads", 1)
    model.setRealParam("numerics/feastol", 1e-9)
    if os.environ.get("PBO_SCIP_TIMELIMIT"):
        model.setRealParam("limits/time", float(os.environ["PBO_SCIP_TIMELIMIT"]))
    if os.environ.get("PBO_SCIP_LOG_DIR"):
        directory = Path(os.environ["PBO_SCIP_LOG_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        model.setLogfile(str(directory / f"{path.stem}_{suffix}.scip.log"))
    model.readProblem(str(path))
    return model


def optimal(model) -> bool:
    model.optimize()
    return str(model.getStatus()) == "optimal"


def certify_mis(candidate: Path, original: Path, backbone: Path,
                edge: tuple[int, int], operation: str) -> dict[str, str] | None:
    """Prove equality of optimal solution sets after a single edge edit."""
    source = load_model(original, "source")
    edited = load_model(candidate, "edit")
    try:
        if not optimal(source) or not optimal(edited):
            return None
        value = source.getObjVal()
        if abs(edited.getObjVal() - value) > 1e-8:
            return None
        larger = source if operation == "add_edge" else edited
        variables = {v.name: v for v in larger.getVars()}
        u, v = (variables[f"x{i}"] for i in edge)
        objective = larger.getObjective()
        sense = larger.getObjectiveSense()
        larger.freeTransform()
        larger.addCons(objective >= value - 1e-8 if sense == "maximize"
                       else objective <= value + 1e-8)
        larger.setObjective(u + v, "maximize")
        if not optimal(larger) or larger.getObjVal() > 1 + 1e-8:
            return None
        names = [v.name for v in source.getVars()]
        labels = loads_backbone(backbone.read_text(encoding="ascii"), names)
        return {name: label.name for name, label in labels.items()}
    finally:
        source.freeProb()
        edited.freeProb()


def exact_backbone(path: Path) -> dict[str, str] | None:
    """Compute all binary backbone labels over the optimal face."""
    model = load_model(path, "backbone")
    try:
        variables = list(model.getVars())
        if any(v.vtype() != "BINARY" for v in variables):
            raise ValueError("Exact backbone requires binary variables")
        if not optimal(model):
            return None
        value = model.getObjVal()
        reference = {v.name: int(model.getVal(v) > 0.5) for v in variables}
        objective, sense = model.getObjective(), model.getObjectiveSense()
        tolerance = 1e-8 * max(1.0, abs(value))
        model.freeTransform()
        model.addCons(objective >= value - tolerance if sense == "maximize"
                      else objective <= value + tolerance)
        unresolved = {v.name: v for v in variables}
        labels = {}
        while unresolved:
            distance = sum(1 - v if reference[name] else v
                           for name, v in unresolved.items())
            model.setObjective(distance, "maximize")
            if not optimal(model):
                return None
            changed = [name for name, v in unresolved.items()
                       if int(model.getVal(v) > 0.5) != reference[name]]
            if not changed:
                labels.update({name: "B1" if reference[name] else "B0"
                               for name in unresolved})
                break
            for name in changed:
                labels[name] = "NB"
                del unresolved[name]
            model.freeTransform()
        return labels
    finally:
        model.freeProb()
