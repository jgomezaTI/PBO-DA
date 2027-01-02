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
    _MIS_EDGE,
    perturb_lp_text,
    perturb_mis_edge_text,
    render_backbone,
)
from scripts.scip_certification import certify_mis, exact_backbone


def mis_addition_from_backbone(original, labels, rng):
    """An edge incident to a backbone-zero vertex preserves every optimum."""
    vertices = sorted(int(name[1:]) for name in labels if re.fullmatch(r"x\d+", name))
    zeros = {int(name[1:]) for name, label in labels.items()
             if re.fullmatch(r"x\d+", name) and label.name == "B0"}
    lines = original.splitlines()
    edges = {tuple(sorted((int(m.group("u")), int(m.group("v")))))
             for line in lines if (m := _MIS_EDGE.match(line))}
    if not zeros or not edges:
        return None
    edge = None
    for _ in range(10000):
        u, v = sorted(rng.sample(vertices, 2))
        if (u in zeros or v in zeros) and (u, v) not in edges:
            edge = (u, v)
            break
    if edge is None:
        return None
    u, v = edge
    insertion = next((i for i, line in enumerate(lines)
                      if line.strip().lower() in {"binary", "binaries"}), None)
    if insertion is None:
        raise ValueError("Missing binary section")
    lines.insert(insertion, f"C_aug_edge_{u}_{v}: + x{u} + x{v} <= 1")
    return "\n".join(lines) + "\n", {
        "operation": "add_edge", "edge": [u, v],
        "certificate": "official_backbone_B0_endpoint",
        "original_edge_count": len(edges), "result_edge_count": len(edges) + 1,
    }, {name: label.name for name, label in labels.items()}


def certify_mis_edge(candidate, original, backbone, edge, operation):
    return certify_mis(candidate, original, backbone, edge, operation)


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
        "version": 4, "solver": "SCIP", "problem": problem, "seed": seed, "attempts": attempts,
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
    previous_log_dir = os.environ.get("PBO_SCIP_LOG_DIR")
    os.environ["PBO_SCIP_LOG_DIR"] = str(partial / "solver-logs")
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
                source_labels = loads_backbone(backbone.read_text(encoding="ascii"), variables)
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
                safe = mis_addition_from_backbone(original, source_labels, rng) if problem == "MIS" else None
                for attempt in range(attempts):
                    if safe:
                        edited, operation, certified = safe
                    elif problem == "MIS":
                        edited, operation = perturb_mis_edge_text(original, rng)
                    else:
                        edited, _ = perturb_lp_text(original, "constraint", rng)
                        operation = {"operation": "single_rhs_change"}
                    candidate.write_text(edited, encoding="ascii")
                    if safe:
                        pass
                    elif problem == "MIS":
                        certified = certify_mis_edge(
                            candidate, instance, backbone, tuple(operation["edge"]),
                            operation["operation"],
                        )
                    else:
                        certified = exact_backbone(candidate)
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
            "train": 800, "validation": 100, "generator_version": 4, "solver": "SCIP",
        }, indent=2) + "\n", encoding="utf-8")
        partial.rename(output)
    finally:
        if previous_log_dir is None:
            os.environ.pop("PBO_SCIP_LOG_DIR", None)
        else:
            os.environ["PBO_SCIP_LOG_DIR"] = previous_log_dir
