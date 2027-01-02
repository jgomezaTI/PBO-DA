"""Materialize selective polarity followed by one certified constraint edit.

The constraint is edited in the original variable coordinates and then mapped
through the selected substitutions. This is equivalent to editing the
corresponding literal constraint after substitution.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import tempfile
from pathlib import Path

from backbone_pbo.backbone import loads_backbone, transform_backbone
from backbone_pbo.io.lp import invert_lp
from scripts.materialize_perturbation import (
    _configure_gurobi_from_colab_secret,
    exact_backbone_lp,
    perturb_lp_text,
    perturb_mis_edge_text,
    render_backbone,
)


def certify_mis_edge(candidate: Path, original: Path, backbone: Path,
                     edge: tuple[int, int], operation: str) -> dict[str, str] | None:
    """Require identical optimal solution sets after a single edge edit."""
    import gurobipy as gp

    env = gp.Env(empty=True)
    models = []
    try:
        env.setParam("OutputFlag", 0)
        for parameter, variable in (
            ("LicenseID", "PBO_GUROBI_LICENSEID"),
            ("WLSAccessID", "PBO_GUROBI_WLSACCESSID"),
            ("WLSSecret", "PBO_GUROBI_WLSSECRET"),
        ):
            if os.environ.get(variable):
                value = int(os.environ[variable]) if parameter == "LicenseID" else os.environ[variable]
                env.setParam(parameter, value)
        env.start()
        for path, suffix in ((original, "source"), (candidate, "edit")):
            model = gp.read(str(path), env=env)
            models.append(model)
            model.Params.OutputFlag = 1
            model.Params.LogToConsole = 0
            model.Params.LogFile = str(
                Path(os.environ["PBO_GUROBI_LOG_DIR"]) / f"{candidate.stem}_{suffix}.gurobi.log"
            )
            model.Params.MIPGap = 0
            model.Params.MIPGapAbs = 0
            model.Params.DualReductions = 0
            model.Params.Threads = 4
            model.Params.TimeLimit = float(os.environ.get("PBO_GUROBI_TIMELIMIT", "900"))
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                return None
        source_model, edited_model = models
        optimum = source_model.ObjVal
        if abs(edited_model.ObjVal - optimum) > 1e-8:
            return None
        # Test the edge on the larger feasible region. For an added edge this
        # is the source; for a removed edge it is the edited model.
        larger = source_model if operation == "add_edge" else edited_model
        objective = larger.getObjective()
        if larger.ModelSense == gp.GRB.MAXIMIZE:
            larger.addConstr(objective >= optimum - 1e-8)
        else:
            larger.addConstr(objective <= optimum + 1e-8)
        u, v = edge
        a, b = larger.getVarByName(f"x{u}"), larger.getVarByName(f"x{v}")
        if a is None or b is None:
            return None
        larger.setObjective(a + b, gp.GRB.MAXIMIZE)
        larger.optimize()
        if larger.Status != gp.GRB.OPTIMAL or larger.ObjVal > 1 + 1e-8:
            return None
        labels = loads_backbone(
            backbone.read_text(encoding="ascii"), [v.VarName for v in source_model.getVars()]
        )
        return {name: label.name for name, label in labels.items()}
    finally:
        for model in models:
            model.dispose()
        env.dispose()


def materialize(source: Path, output: Path, *, problem: str, seed: int, attempts: int) -> None:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    payload = json.loads((source / "partitions.json").read_text(encoding="utf-8"))
    parts = payload.get("partitions", payload)
    if len(parts["train"]) != 800 or len(parts["validation"]) != 100:
        raise ValueError("Expected the complete 800/100 source partitions")
    names = [name for split in ("train", "validation", "test") for name in parts.get(split, [])]
    if len(names) != len(set(names)):
        raise ValueError("Source partitions contain duplicate instance names")
    for name in names:
        if Path(name).name != name or not (source / "instance" / name).is_file() or not (
            source / "backbone" / f"{name}.backbone"
        ).is_file():
            raise ValueError(f"Missing or invalid source pair: {name}")
    partial = output.with_name(f".{output.name}.partial")
    recipe = {
        "version": 2, "problem": problem, "seed": seed, "attempts": attempts,
        "source": str(source),
        "source_manifest_sha256": hashlib.sha256(
            (source / "partitions.json").read_bytes()
        ).hexdigest(),
    }
    recipe_path = partial / "generation-recipe.json"
    if partial.exists():
        if not recipe_path.is_file() or json.loads(recipe_path.read_text()) != recipe:
            raise ValueError(f"Incompatible partial dataset: {partial}")
    else:
        partial.mkdir(parents=True)
        recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    for directory in ("instance", "backbone", "provenance", "solver-logs"):
        (partial / directory).mkdir(exist_ok=True)
    _configure_gurobi_from_colab_secret()
    previous_log_dir = os.environ.get("PBO_GUROBI_LOG_DIR")
    os.environ["PBO_GUROBI_LOG_DIR"] = str(partial / "solver-logs")
    final_train = []
    try:
        with tempfile.TemporaryDirectory(prefix="pbo-candidate-") as temp:
            for index, name in enumerate(parts["train"]):
                instance = source / "instance" / name
                backbone = source / "backbone" / f"{name}.backbone"
                original = instance.read_text(encoding="ascii")
                variables = sorted(set(re.findall(r"\b(?:x|v)\d+\b", original)))
                if len(variables) < 2:
                    raise ValueError(f"Insufficient variables: {name}")
                loads_backbone(backbone.read_text(encoding="ascii"), variables)
                derived = f"aug0_polarity_{name}"
                final_train.append(derived)
                target = partial / "instance" / derived
                target_bb = partial / "backbone" / f"{derived}.backbone"
                record = partial / "provenance" / f"{derived}.json"
                digest = hashlib.sha256(
                    (original + "\0" + backbone.read_text(encoding="ascii")).encode("ascii")
                ).hexdigest()
                if target.is_file() and target_bb.is_file() and record.is_file():
                    saved = json.loads(record.read_text(encoding="utf-8"))
                    if saved["source_sha256"] != digest:
                        raise ValueError(f"Source changed: {name}")
                    if saved.get("output_sha256") != hashlib.sha256(
                        target.read_bytes() + b"\0" + target_bb.read_bytes()
                    ).hexdigest():
                        raise ValueError(f"Partial output changed: {name}")
                    continue
                seed_bytes = hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8]
                rng = random.Random(int.from_bytes(seed_bytes, "big"))
                selected = set(rng.sample(variables, max(1, len(variables) // 2)))
                candidate = Path(temp) / derived
                for attempt in range(attempts):
                    if problem == "MIS":
                        edited, operation = perturb_mis_edge_text(original, rng)
                    else:
                        edited, _ = perturb_lp_text(original, "constraint", rng)
                        operation = {"operation": "single_rhs_change"}
                    candidate.write_text(edited, encoding="ascii")
                    if problem == "MIS":
                        certified = certify_mis_edge(
                            candidate, instance, backbone, tuple(operation["edge"]),
                            operation["operation"],
                        )
                    else:
                        certified = exact_backbone_lp(candidate)
                    if certified is not None:
                        break
                else:
                    raise RuntimeError(f"No certified constraint edit for {name}")
                # Transform the certified labels together with the variables.
                transformed = invert_lp(edited, selected)
                certified_labels = loads_backbone(render_backbone(certified), variables)
                transformed_labels = {
                    variable: label.name
                    for variable, label in transform_backbone(certified_labels, selected).items()
                }
                target.write_text(transformed, encoding="ascii")
                target_bb.write_text(render_backbone(transformed_labels), encoding="ascii")
                record.write_text(json.dumps({
                    "source": name, "source_sha256": digest,
                    "output_sha256": hashlib.sha256(
                        target.read_bytes() + b"\0" + target_bb.read_bytes()
                    ).hexdigest(),
                    "flipped_variables": sorted(selected), "constraint": operation,
                    "attempt": attempt + 1,
                }, indent=2) + "\n", encoding="utf-8")
                print(f"Certified {index + 1}/800 {name}", flush=True)
        for split in ("validation", "test"):
            for name in parts.get(split, []):
                shutil.copy2(source / "instance" / name, partial / "instance" / name)
                shutil.copy2(source / "backbone" / f"{name}.backbone",
                             partial / "backbone" / f"{name}.backbone")
                if (source / "instance" / name).read_bytes() != (
                    partial / "instance" / name
                ).read_bytes() or (source / "backbone" / f"{name}.backbone").read_bytes() != (
                    partial / "backbone" / f"{name}.backbone"
                ).read_bytes():
                    raise ValueError(f"Unchanged partition copy failed: {name}")
        result_parts = {"train": final_train, "validation": list(parts["validation"]),
                        "test": list(parts.get("test", []))}
        (partial / "partitions.json").write_text(
            json.dumps(result_parts, indent=2) + "\n", encoding="utf-8"
        )
        (partial / "combination.json").write_text(json.dumps({
            "kind": "combined", "seed": seed, "stages": ["selective-polarity", "constraint"],
            "source": str(source), "source_train": 800, "generated": 800,
            "train": 800, "validation": 100, "generator_version": 2,
        }, indent=2) + "\n", encoding="utf-8")
        partial.rename(output)
    finally:
        if previous_log_dir is None:
            os.environ.pop("PBO_GUROBI_LOG_DIR", None)
        else:
            os.environ["PBO_GUROBI_LOG_DIR"] = previous_log_dir
