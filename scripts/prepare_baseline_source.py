"""Prepare an unaugmented baseline from the official Drive source and archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

from backbone_pbo.backbone import BackboneLabel, dumps_backbone, loads_backbone
from backbone_pbo.dataset.audit import load_partitions, sha256_file

ARCHIVES = {
    "CA": {
        "name": "CA-Full-800-100-2026-11-24.zip",
        "id": "1mux6avBmECUiGCMBZeMGveml_QIke1ZD",
        "sha256": "2d2116e540d974dfe9383f81c2a2c63a2c07d2d039ef04e09f7cec57d1e5fec3",
    },
    "MIS": {
        "name": "MIS-Full-800-100-2026-11-24.zip",
        "id": "11q15s_q3UF77xIX7NaOxIgTRi-qgA4",
        "sha256": "38f3ef2ed07fd76a2bd1c3f4e683a6af07778c094dec2706c9ca854d77fe8667",
    },
}


def prepare(problem: str, source: Path, archive: Path, output: Path) -> dict:
    spec = ARCHIVES[problem]
    if sha256_file(archive) != spec["sha256"]:
        raise ValueError(f"Archive checksum mismatch: {archive}")
    parts = load_partitions(source / "partitions.json")
    if len(parts.get("train", [])) != 800 or len(parts.get("validation", [])) != 100:
        raise ValueError("Expected the official 800/100 partitions")
    names = [name for split in parts.values() for name in split]
    if len(names) != len(set(names)) or any(Path(n).name != n for n in names):
        raise ValueError("Duplicate or unsafe instance names")
    manifest = json.loads((source / "source.json").read_text(encoding="utf-8"))
    if manifest.get("dataset") != problem:
        raise ValueError("Source manifest has the wrong benchmark")
    source_hashes = {row["local_name"]: row["sha256"] for row in manifest["files"]}
    partial = output.with_name(output.name + ".partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"Use a fresh local workspace: {output}")
    records = []
    with zipfile.ZipFile(archive) as z:
        archived = json.loads(z.read(f"{problem}-Full/partitions.json"))
        archived = archived.get("partitions", archived)
        if any(set(parts.get(k, [])) != set(archived.get(k, []))
               for k in set(parts) | set(archived)):
            raise ValueError("Drive partitions differ from the audited archive")
        (partial / "instance").mkdir(parents=True)
        (partial / "backbone").mkdir()
        for i, name in enumerate(names, 1):
            instance = (source / "instance" / name).read_bytes()
            archived_instance = z.read(f"{problem}-Full/instance/{name}")
            if (hashlib.sha256(instance).hexdigest() != source_hashes.get(name)
                    or instance != archived_instance):
                raise ValueError(f"Instance differs from official source/archive: {name}")
            variables = set(re.findall(r"\bx\d+\b", instance.decode("ascii")))
            if not variables:
                raise ValueError(f"No variables in {name}")
            raw = (source / "backbone" / (name + ".backbone")).read_text(encoding="ascii")
            original = loads_backbone(raw, variables)
            archived_raw = z.read(f"{problem}-Full/backbone/{name}.backbone").decode("ascii")
            certified = loads_backbone(archived_raw, variables)
            if any(original[v] != BackboneLabel.NB and original[v] != certified[v]
                   for v in variables):
                raise ValueError(f"Conflicting fixed label in {name}")
            changed = sum(original[v] != certified[v] for v in variables)
            (partial / "instance" / name).write_bytes(instance)
            # Preserve source labels unless the audited archive restores missing fixed labels.
            (partial / "backbone" / (name + ".backbone")).write_text(
                dumps_backbone(certified) if changed else raw, encoding="ascii", newline="\n")
            if changed:
                records.append({"instance": name, "restored_fixed_labels": changed})
            if i % 100 == 0 or i == len(names):
                print(f"SOURCE_AUDIT {problem} {i}/{len(names)}", flush=True)
    shutil.copy2(source / "partitions.json", partial / "partitions.json")
    shutil.copy2(source / "source.json", partial / "source.json")
    audit = {
        "problem": problem, "train": len(parts["train"]),
        "validation": len(parts["validation"]), "test": len(parts.get("test", [])),
        "source_partitions_sha256": sha256_file(source / "partitions.json"),
        "source_manifest_sha256": sha256_file(source / "source.json"),
        "archive_drive_id": spec["id"], "archive_sha256": spec["sha256"],
        "restored_backbones": records,
        "method": "Official unaugmented instances; restore missing fixed labels from audited archive.",
    }
    (partial / "source-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    partial.rename(output)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("problem", choices=ARCHIVES)
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.problem, args.source, args.archive, args.output)
