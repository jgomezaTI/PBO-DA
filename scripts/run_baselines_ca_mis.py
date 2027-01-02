"""Run the full unaugmented CA/MIS baselines, with persistent Drive outputs."""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from backbone_pbo.dataset.backpas import collect_training_results
from backbone_pbo.dataset.audit import load_partitions
from prepare_baseline_source import ARCHIVES, prepare

BACKPAS_COMMIT = "b5c633579fa73d673f3c4e65e177c89bcddea3d7"
EPOCHS = 200


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_logged(command: list[str], log: Path, repo: Path) -> None:
    print("START", " ".join(command), flush=True)
    with log.open("w", encoding="utf-8") as stream:
        with subprocess.Popen(command, cwd=repo, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace",
                              bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)


def run_problem(problem: str, root: Path, workspace: Path, repo: Path, threads: int) -> None:
    source = root / "data/backpas" / problem
    archive = root / "data/backpas/reconciled-800-100-v1-2026-11-24" / ARCHIVES[problem]["name"]
    work = root / "results" / problem / "baseline/seed-0"
    if work.exists() and any(work.iterdir()):
        raise FileExistsError(f"Existing result at {work}; audit and archive it before starting.")
    work.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    upstream = repo / "external/backpas"
    upstream_commit = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if upstream_commit != BACKPAS_COMMIT:
        raise ValueError(f"Unexpected BackPaS commit: {upstream_commit}")
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    base = {"job": f"{problem}/baseline/seed-0", "code_commit": commit, "device": device,
            "train_count": None, "validation_count": None, "test_count": None}

    def status(state: str, stage: str, **extra: object) -> None:
        write_json(work / "status.json", {**base, "state": state, "stage": stage,
                                         "updated_at": now(), **extra})
        print("STATUS", problem, state, stage, flush=True)

    try:
        status("preparing", "source_audit")
        dataset = workspace / problem
        audit = prepare(problem, source, archive, dataset)
        shutil.copy2(dataset / "source-audit.json", work / "source-audit.json")
        parts = load_partitions(dataset / "partitions.json")
        base.update(train_count=len(parts["train"]), validation_count=len(parts["validation"]),
                    test_count=len(parts.get("test", [])))
        status("preparing", "backpas_inputs")
        run_logged([sys.executable, str(repo / "scripts/prepare_backpas_graphs.py"), str(dataset),
                    "--upstream", str(upstream)], work / "preparation.log", repo)
        partitions = {"ml_partitions": {"train": parts["train"], "valid": parts["validation"],
                      "test": parts.get("test", [])},
                      "trust_regions_partitions": {"valid": [], "test": []}}
        with (work / "partitions.pkl").open("wb") as stream:
            pickle.dump(partitions, stream, protocol=pickle.HIGHEST_PROTOCOL)
        write_json(work / "partitions.json", partitions)
        started = now()
        status("training", "training", epochs=EPOCHS)
        command = [sys.executable, str(repo / "scripts/run_backpas_seeded.py"), "--script",
                   str(upstream / "src/3_train.py"), "--seed", "0", "--threads", str(threads), "--",
                   "--ml_dataset_path", str(dataset / "ml_dataset_literals"),
                   "--dataset_wkdir_path", str(work), "--graph_type", "literals",
                   "--layer_type", "GTR", "--num_layers", "8", "--epochs", str(EPOCHS),
                   "--learning_rate", "0.001", "--batch_size", "32",
                   "--batch_accumulation_size", "32"]
        if cuda:
            command.append("--use_cuda")
        run_logged(command, work / "training-process.log", repo)
        collect_training_results(dataset, work, seed=0, epochs=EPOCHS, threads=threads,
                                 started=started, runtime="colab", device=device,
                                 batch_size=32, batch_accumulation_size=32)
        with (work / "training-log.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if {int(r["epoch"]) for r in rows if r["partition"] == "valid"} != set(range(EPOCHS)):
            raise ValueError("Incomplete validation log")
        for name in ("best-model.pth", "last-model.pth", "last-optimizer.pth", "metrics.json",
                     "experiment-report.md", "run-manifest.json"):
            if not (work / name).is_file():
                raise FileNotFoundError(name)
        manifest_path = work / "run-manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(code_commit=commit, source_archive=ARCHIVES[problem],
                        source_audit="source-audit.json",
                        hardware={"device": device, "threads": threads,
                                  "accelerator": torch.cuda.get_device_name(0) if cuda else None,
                                  "platform": platform.platform()})
        write_json(manifest_path, manifest)
        status("completed", "complete", epochs=EPOCHS, last_completed_epoch=EPOCHS - 1)
    except BaseException as exc:
        status("failed", "execution", error=repr(exc))
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--problems", nargs="+", choices=("CA", "MIS"), default=["CA", "MIS"])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if len(args.problems) != len(set(args.problems)) or args.threads < 1:
        parser.error("Problems must be unique and threads positive")
    args.workspace.mkdir(parents=True, exist_ok=True)
    for problem in args.problems:
        run_problem(problem, args.root.resolve(), args.workspace.resolve(), args.repo.resolve(), args.threads)


if __name__ == "__main__":
    main()
