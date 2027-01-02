"""Repair missing selective polarity in CA v7 while retaining certified edits."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backbone_pbo.backbone import loads_backbone, transform_backbone
from backbone_pbo.io.lp import invert_lp
from scripts.materialize_perturbation import render_backbone
from scripts.materialize_perturbation import perturb_lp_text
from scripts.scip_certification import exact_backbone

REL = re.compile(r"^(.*?)(<=|>=|=)([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)$")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_constraint_only(source: str, legacy: str) -> None:
    """Require exactly one RHS change and identical remaining LP content."""
    a = [re.sub(r"\s+", "", line) for line in source.splitlines() if line.strip()]
    b = [re.sub(r"\s+", "", line) for line in legacy.splitlines() if line.strip()]
    if len(a) != len(b):
        raise ValueError("LP line counts differ")
    differences = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
    if len(differences) != 1:
        raise ValueError(f"Expected one changed constraint, got {len(differences)}")
    x, y = (REL.fullmatch(line) for line in differences[0])
    if not x or not y or x.group(1, 2) != y.group(1, 2):
        raise ValueError("Changed row is not a pure RHS edit")
    if abs(abs(float(x.group(3)) - float(y.group(3))) - 1) > 1e-8:
        raise ValueError("RHS change is not ±1")


def repair(source: Path, legacy: Path, output: Path) -> None:
    source, legacy, output = source.resolve(), legacy.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    official = json.loads((source / "partitions.json").read_text())
    official = official.get("partitions", official)
    old = json.loads((legacy / "partitions.json").read_text())
    old = old.get("partitions", old)
    if len(official["train"]) != 800 or len(official["validation"]) != 100:
        raise ValueError("Incomplete official dataset")
    expected = ["aug0_polarity_" + name for name in official["train"]]
    if old["train"] != expected or any(
        old.get(split, []) != official.get(split, []) for split in ("validation", "test")
    ):
        raise ValueError("Legacy partitions do not match official source")
    solver = json.loads((legacy / "augmentation.json").read_text()).get("label_solver", "")
    if "Gurobi backbone" not in solver:
        raise ValueError("Legacy labels lack the expected solver provenance")
    recipe = {
        "version": 4, "source": str(source), "legacy": str(legacy),
        "source_manifest_sha256": digest((source / "partitions.json").read_bytes()),
        "legacy_manifest_sha256": digest((legacy / "partitions.json").read_bytes()),
        "seed": 0, "method": "repair_polarity_preserve_legacy_constraint_labels",
    }
    partial = output.with_name("." + output.name + ".partial")
    recipe_path = partial / "generation-recipe.json"
    if partial.exists():
        if not recipe_path.is_file() or json.loads(recipe_path.read_text()) != recipe:
            raise ValueError("Incompatible repair partial")
    else:
        partial.mkdir(parents=True)
        recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
    for folder in ("instance", "backbone", "provenance"):
        (partial / folder).mkdir(exist_ok=True)
    for i, (name, derived) in enumerate(zip(official["train"], expected, strict=True)):
        original = (source / "instance" / name).read_text(encoding="ascii")
        variables = sorted(set(re.findall(r"\b(?:x|v)\d+\b", original)))
        rng = random.Random(int.from_bytes(hashlib.sha256(f"0:{name}".encode()).digest()[:8], "big"))
        selected = set(rng.sample(variables, max(1, len(variables) // 2)))
        reused = True
        try:
            lp = (legacy / "instance" / derived).read_text(encoding="ascii")
            bb = (legacy / "backbone" / (derived + ".backbone")).read_text(encoding="ascii")
            verify_constraint_only(original, lp)
            labels = loads_backbone(bb, variables)
        except (FileNotFoundError, ValueError):
            reused = False
            with tempfile.TemporaryDirectory(prefix="pbo-ca-repair-") as temp:
                candidate = Path(temp) / "candidate.lp"
                for _ in range(20):
                    lp, _ = perturb_lp_text(original, "constraint", rng)
                    verify_constraint_only(original, lp)
                    candidate.write_text(lp, encoding="ascii")
                    certified = exact_backbone(candidate)
                    if certified is not None:
                        break
                else:
                    raise RuntimeError(f"No certified replacement: {name}")
            bb = render_backbone(certified)
            labels = loads_backbone(bb, variables)
        transformed = invert_lp(lp, selected)
        transformed_bb = render_backbone({
            k: v.name for k, v in transform_backbone(labels, selected).items()
        })
        target = partial / "instance" / derived
        target_bb = partial / "backbone" / (derived + ".backbone")
        record = partial / "provenance" / (derived + ".json")
        evidence = {
            "source": name, "legacy_lp_sha256": digest(lp.encode("ascii")),
            "legacy_backbone_sha256": digest(bb.encode("ascii")),
            "output_sha256": digest((transformed + "\0" + transformed_bb).encode("ascii")),
            "flipped_variables": sorted(selected), "constraint_rhs_verified": True,
            "legacy_constraint_reused": reused,
        }
        if record.exists():
            if json.loads(record.read_text()) != evidence or not target.is_file() or not target_bb.is_file():
                raise ValueError(f"Invalid partial record: {derived}")
            if target.read_text(encoding="ascii") != transformed or target_bb.read_text(encoding="ascii") != transformed_bb:
                raise ValueError(f"Modified partial: {derived}")
            continue
        target.write_text(transformed, encoding="ascii")
        target_bb.write_text(transformed_bb, encoding="ascii")
        record.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(f"Repaired {i + 1}/800 {name}", flush=True)
    for split in ("validation", "test"):
        for name in official.get(split, []):
            for folder, filename in (("instance", name), ("backbone", name + ".backbone")):
                src = source / folder / filename
                old_file = legacy / folder / filename
                if src.read_bytes() != old_file.read_bytes():
                    raise ValueError(f"Legacy changed {split}: {filename}")
                shutil.copy2(src, partial / folder / filename)
    (partial / "partitions.json").write_text(json.dumps(old, indent=2) + "\n")
    (partial / "combination.json").write_text(json.dumps({
        "kind": "combined", "seed": 0, "stages": ["selective-polarity", "constraint"],
        "source": str(source), "legacy": str(legacy), "source_train": 800,
        "generated": 800, "train": 800, "validation": 100, "generator_version": 4,
        "solver": "legacy Gurobi labels; bijective polarity transformation",
    }, indent=2) + "\n")
    partial.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repair(args.source, args.legacy, args.output)
