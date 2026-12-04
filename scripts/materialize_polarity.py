"""Materialize a polarity treatment without touching the source dataset."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from backbone_pbo.backbone import dumps_backbone, flip_backbone_label, loads_backbone
from backbone_pbo.io.lp import invert_lp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    partitions = json.loads((source / "partitions.json").read_text(encoding="utf-8"))["partitions"]
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {output}")
    partial = output.with_name(f".{output.name}.partial")
    (partial / "instance").mkdir(parents=True, exist_ok=True)
    (partial / "backbone").mkdir(parents=True, exist_ok=True)
    derived: list[str] = []
    for partition, names in partitions.items():
        for name in names:
            source_instance = source / "instance" / name
            source_backbone = source / "backbone" / f"{name}.backbone"
            if not source_instance.exists() or not source_backbone.exists():
                raise FileNotFoundError(name)
            if partition == "train":
                target_name = f"polarity_{name}"
                target_instance = partial / "instance" / target_name
                target_backbone = partial / "backbone" / f"{target_name}.backbone"
                if not (target_instance.is_file() and target_backbone.is_file()):
                    target_instance.write_text(
                        invert_lp(source_instance.read_text(encoding="ascii")),
                        encoding="ascii",
                    )
                    source_text = source_instance.read_text(encoding="ascii")
                    variables = set(re.findall(r"\b(?:v|x)\d+\b", source_text))
                    labels = loads_backbone(
                        source_backbone.read_text(encoding="ascii"), variables
                    )
                    transformed = {key: flip_backbone_label(value) for key, value in labels.items()}
                    target_backbone.write_text(
                        dumps_backbone(transformed), encoding="ascii"
                    )
                derived.append(target_name)
            if not (partial / "instance" / name).is_file():
                shutil.copy2(source_instance, partial / "instance" / name)
            if not (partial / "backbone" / f"{name}.backbone").is_file():
                shutil.copy2(source_backbone, partial / "backbone" / f"{name}.backbone")
    output_partitions = {
        "train": partitions["train"] + derived,
        "validation": list(partitions.get("validation", [])),
        "test": list(partitions.get("test", [])),
    }
    (partial / "partitions.json").write_text(
        json.dumps(output_partitions, indent=2) + "\n", encoding="utf-8"
    )
    partial.replace(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

