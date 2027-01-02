"""Restore MIS labels from the checksum-verified thesis archive into a new dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from backbone_pbo.backbone import BackboneLabel, dumps_backbone, loads_backbone
from backbone_pbo.dataset.audit import load_partitions

ARCHIVE_SHA256 = "38f3ef2ed07fd76a2bd1c3f4e683a6af07778c094dec2706c9ca854d77fe8667"
ARCHIVE_DRIVE_ID = "11q15s_q3UF77xIX7NaOxIgTRi-qgA4"


def repair(source: Path, archive: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    if hashlib.file_digest(archive.open("rb"), "sha256").hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Archive does not match the Drive SHA256SUMS.txt")
    parts = load_partitions(source / "partitions.json")
    assert len(parts["train"]) == 800 and len(parts["validation"]) == 100
    changes = []
    totals = {}
    with zipfile.ZipFile(archive) as z:
        archived_parts = json.loads(z.read("MIS-Full/partitions.json"))
        archived_parts = archived_parts.get("partitions", archived_parts)
        for split in ("train", "validation", "test"):
            if set(parts.get(split, [])) != set(archived_parts.get(split, [])):
                raise ValueError(f"Archive partition differs: {split}")
            totals[split] = Counter()
            for name in parts.get(split, []):
                lp = (source / "instance" / name).read_text(encoding="ascii")
                archived_lp = z.read(f"MIS-Full/instance/{name}").decode("ascii")
                if lp.splitlines() != archived_lp.splitlines():
                    raise ValueError(f"Archive instance differs: {name}")
                variables = set(re.findall(r"\bx\d+\b", lp))
                old = loads_backbone((source / "backbone" / (name + ".backbone")).read_text(), variables)
                raw = z.read(f"MIS-Full/backbone/{name}.backbone").decode("ascii")
                new = loads_backbone(raw, variables)
                if any(old[v] != BackboneLabel.NB and old[v] != new[v] for v in variables):
                    raise ValueError(f"Conflicting fixed label: {name}")
                totals[split].update(label.name for label in new.values())
                edges = re.findall(r": \+ x(\d+) \+ x(\d+) <= 1", lp)
                for a, b in edges:
                    if new[f"x{a}"] == BackboneLabel.B1 and new[f"x{b}"] != BackboneLabel.B0:
                        raise ValueError(f"Invalid B1 neighbor: {name}")
                    if new[f"x{b}"] == BackboneLabel.B1 and new[f"x{a}"] != BackboneLabel.B0:
                        raise ValueError(f"Invalid B1 neighbor: {name}")
                if old != new:
                    changes.append((name, dumps_backbone(new), sum(old[v] != new[v] for v in variables)))
    # Preserve the input and publish only after all archive checks pass.
    partial = output.with_name("." + output.name + ".partial")
    if partial.exists():
        raise FileExistsError(partial)
    shutil.copytree(source, partial)
    records = []
    for name, content, count in changes:
        (partial / "backbone" / (name + ".backbone")).write_text(content, encoding="ascii", newline="\n")
        records.append({"instance": name, "restored_fixed_labels": count})
    (partial / "source-repair.json").write_text(json.dumps({
        "archive_drive_id": ARCHIVE_DRIVE_ID, "archive_sha256": ARCHIVE_SHA256,
        "method": "restore missing fixed labels from the audited original archive",
        "changes": records, "label_totals": {k: dict(v) for k,v in totals.items()},
    }, indent=2) + "\n", encoding="utf-8")
    partial.rename(output)
    print("REPAIRED", len(changes), "LABEL_TOTALS", dict(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repair(args.source, args.archive, args.output)
