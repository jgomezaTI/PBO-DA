#!/usr/bin/env python3
"""Run one reproducible BackPaS job from a persistent local/Drive workspace.

The workspace can be a Google Drive mount in Colab. Only the selected job is
executed, so multiple Colab sessions can run different matrix rows safely.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def read_jobs(path: Path) -> tuple[dict, list[dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("defaults", {}), payload["jobs"]


def find_job(jobs: list[dict], job_id: str) -> dict:
    for job in jobs:
        candidate = f"{job['problem']}/{job['technique']}/seed-{job['seed']}"
        if candidate == job_id:
            return job
    raise SystemExit(f"Unknown job {job_id!r}; expected one of: " + ", ".join(
        f"{j['problem']}/{j['technique']}/seed-{j['seed']}" for j in jobs
    ))


def write_status(path: Path, **fields: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    current = {}
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
    current.update(fields, updated_at=datetime.now(timezone.utc).isoformat())
    path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def ensure_upstreams(repo: Path) -> None:
    """Materialize the pinned upstream checkouts required by BackPaS."""
    upstreams = (
        ("backpas", "https://github.com/bryan-alvarado-ulloa/backpas.git",
         "b5c633579fa73d673f3c4e65e177c89bcddea3d7"),
    )
    external = repo / "external"
    external.mkdir(parents=True, exist_ok=True)
    for name, url, commit in upstreams:
        destination = external / name
        if not (destination / ".git").is_dir():
            print(f"UPSTREAM_CLONE_START {name}", flush=True)
            subprocess.run(["git", "clone", "--filter=blob:none", url, str(destination)],
                           cwd=repo, check=True, timeout=600)
            print(f"UPSTREAM_CLONE_DONE {name}", flush=True)
        print(f"UPSTREAM_FETCH_START {name} {commit}", flush=True)
        subprocess.run(["git", "-C", str(destination), "fetch", "--quiet", "origin", commit],
                       check=True, timeout=600)
        subprocess.run(["git", "-C", str(destination), "checkout", "--quiet", "--detach", commit],
                       check=True, timeout=120)
        print(f"UPSTREAM_READY {name} {commit}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--matrix", type=Path, default=Path("configs/cloud_jobs.json"))
    parser.add_argument("--job", required=True, help="PROBLEM/TECHNIQUE/seed-N")
    parser.add_argument("--drive-root", type=Path, help="Persistent Drive directory")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-completed", action="store_true",
                        help="Allow rerunning a job whose work directory already has final metrics")
    parser.add_argument("--allow-existing", action="store_true",
                        help="Permit use of a pre-existing local results directory")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    matrix_path = (repo / args.matrix).resolve() if not args.matrix.is_absolute() else args.matrix
    defaults, jobs = read_jobs(matrix_path)
    job = find_job(jobs, args.job)
    epochs = args.epochs or defaults.get("epochs", 200)
    threads = args.threads or defaults.get("threads", 2)
    work = repo / "results" / job["problem"] / job["technique"] / f"seed-{job['seed']}"
    if args.drive_root:
        # Write checkpoints directly to Drive so an interrupted Colab runtime
        # still leaves the latest epoch available for --resume.
        # The caller supplies the exact artifact root. Final thesis runs must
        # be placed under Drive/results rather than implicitly nested in runs.
        work = args.drive_root / job["problem"] / job["technique"] / f"seed-{job['seed']}"
    completed_markers = (work / "metrics.json", work / "experiment-status.json")
    if not args.allow_completed and any(marker.exists() for marker in completed_markers):
        raise SystemExit(
            f"Refusing to rerun completed job {args.job}; existing result found in {work}. "
            "Use --allow-completed only for an intentional reproduction."
        )
    status = work / "status.json"
    # A stale "training" marker can remain after a Colab runtime is reclaimed.
    # A live process is identified by the caller/runtime, not this Drive file;
    # callers must ensure only one session starts this job at a time.
    dataset = (repo / job["dataset"]).resolve()
    if args.dry_run:
        print(f"job={args.job}")
        print(f"dataset={dataset}")
        print(f"work={work}")
        print(f"generation={job.get('augmentation_kind', 'existing dataset')}")
        return 0
    work.mkdir(parents=True, exist_ok=True)
    write_status(status, job=args.job, state="generating" if job.get("augmentation_kind") else "preparing",
                 stage="initializing", return_code=None, train_count=None, validation_count=None)
    if job.get("combination"):
        if dataset.exists():
            manifest_path = dataset / "combination.json"
            if not manifest_path.is_file():
                raise SystemExit(f"Combined dataset exists without a combination manifest: {dataset}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("stages") != job["combination"] or int(manifest.get("generated", 0)) <= 0:
                raise SystemExit(f"Existing combined dataset recipe does not match this job: {dataset}")
            if job["combination"] == ["selective-polarity", "constraint"] and manifest.get("generator_version") not in (3, 4):
                raise SystemExit(
                    f"Unverified legacy selective-constraint dataset: {dataset}. "
                    "Regenerate with generator_version=3 or 4 before training."
                )
            print(f"Reusing validated combined dataset: {dataset}", flush=True)
        else:
            source = (repo / job["source_dataset"]).resolve()
            generator = [sys.executable, "scripts/materialize_combined.py", str(source), str(dataset),
                         "--kinds", ",".join(job["combination"]), "--seed", str(job["seed"]),
                         "--replicas", "1", "--attempts", "20", "--problem", job["problem"]]
            print("Generating combined dataset:", " ".join(generator), flush=True)
            generation_log = work / "generation.log"
            generated = subprocess.run(
                generator,
                cwd=repo,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            generation_log.write_text(generated.stdout or "", encoding="utf-8")
            print(generated.stdout or "", end="", flush=True)
            if generated.returncode != 0:
                write_status(status, job=args.job, state="failed", stage="generation",
                             return_code=generated.returncode,
                             log=str(generation_log))
                return generated.returncode
    elif job.get("augmentation_kind"):
        if dataset.exists():
            manifest_path = dataset / "augmentation.json"
            if not manifest_path.is_file():
                raise SystemExit(f"Dataset exists without a complete augmentation manifest: {dataset}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = {"kind": job["augmentation_kind"], "seed": job["seed"],
                        "replicas_per_train_instance": job.get("replicas", 1),
                        "attempts_per_replica": job.get("attempts", 20)}
            if any(manifest.get(key) != value for key, value in expected.items()):
                raise SystemExit(f"Existing generated dataset recipe does not match this job: {dataset}")
            if int(manifest.get("generated", 0)) <= 0:
                raise SystemExit(f"Existing generated dataset has no derived train instances: {dataset}")
            print(f"Reusing validated generated dataset: {dataset}", flush=True)
        else:
            source = (repo / job["source_dataset"]).resolve()
            generator = [sys.executable, "scripts/materialize_perturbation.py", str(source), str(dataset),
                         "--kind", job["augmentation_kind"], "--seed", str(job["seed"]),
                         "--replicas", str(job.get("replicas", 1)), "--attempts", str(job.get("attempts", 20))]
            print("Generating dataset:", " ".join(generator), flush=True)
            generator_env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            if args.drive_root:
                generator_env["PBO_GUROBI_LOG_DIR"] = str(work / "gurobi")
            try:
                generated = subprocess.run(generator, cwd=repo, env=generator_env)
            except KeyboardInterrupt:
                write_status(status, job=args.job, state="interrupted", stage="generation")
                raise
            if generated.returncode != 0:
                write_status(status, job=args.job, state="failed", stage="generation",
                             return_code=generated.returncode)
                return generated.returncode
    if not dataset.is_dir():
        raise SystemExit(f"Dataset directory is missing: {dataset}")

    partitions_path = dataset / "partitions.json"
    if not partitions_path.is_file():
        raise SystemExit(f"Dataset is missing its official partition manifest: {partitions_path}")
    # Manifests produced by materialize_combined.py are direct maps
    # (train/validation/test). Accept the legacy wrapped form as well.
    manifest = json.loads(partitions_path.read_text(encoding="utf-8"))
    partitions = manifest.get("partitions", manifest) if isinstance(manifest, dict) else {}
    train_count = len(partitions.get("train", []))
    validation_count = len(partitions.get("validation", []))
    write_status(status, job=args.job, state="preparing", stage="preflight",
                 train_count=train_count, validation_count=validation_count)
    if train_count != 800 or validation_count != 100:
        write_status(status, job=args.job, state="failed", stage="preflight",
                     return_code=2, train_count=train_count,
                     validation_count=validation_count)
        raise SystemExit(
            f"Invalid thesis partitions for {args.job}: train={train_count}, "
            f"validation={validation_count}; expected train=800, validation=100"
        )

    # BackPaS needs graph caches and a fixed partitions.pkl under each job's
    # work directory. Build them on demand once for newly materialized data.
    write_status(status, job=args.job, state="preparing", stage="upstreams")
    ensure_upstreams(repo)
    runner_env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": os.pathsep.join(
            item for item in (str(repo / "src"), os.environ.get("PYTHONPATH", "")) if item
        ),
    }
    graph_cache = dataset / "ml_dataset_literals"
    if not (work / "partitions.pkl").exists() or not graph_cache.is_dir():
        write_status(status, job=args.job, state="preparing", stage="backpas_inputs")
        # Invoke the checked-out CLI by absolute path as well as setting
        # PYTHONPATH.  This avoids Colab's module-resolution differences and
        # never recomputes the labelled backbones; prepare-backpas only builds
        # the ML graph cache and the partition pickle from existing artifacts.
        cli = repo / "src" / "backbone_pbo" / "cli.py"
        if not cli.is_file():
            raise SystemExit(f"Missing backbone CLI: {cli}")
        prepare = [sys.executable, str(cli), "prepare-backpas", str(dataset),
                   "--work-dir", str(work), "--runtime", "colab"]
        print("Preparing BackPaS inputs:", " ".join(prepare), flush=True)
        preparation_log = work / "preparation.log"
        try:
            prepared = subprocess.run(
                prepare,
                cwd=repo,
                env=runner_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=3600,
            )
        except subprocess.TimeoutExpired as exc:
            preparation_log.write_text(
                (exc.stdout or "") + "\nPREPARATION_TIMEOUT 3600s\n", encoding="utf-8"
            )
            write_status(status, job=args.job, state="failed", stage="preparation_timeout",
                         return_code=124, log=str(preparation_log))
            raise SystemExit("BackPaS preparation exceeded 3600 seconds")
        preparation_log.write_text(prepared.stdout or "", encoding="utf-8")
        print(prepared.stdout or "", end="", flush=True)
        if prepared.returncode != 0:
            write_status(status, job=args.job, state="failed", stage="preparation",
                         return_code=prepared.returncode,
                         log=str(preparation_log))
            return prepared.returncode

    command = [sys.executable, "-m", "backbone_pbo.cli", "train-backpas", str(dataset),
               "--work-dir", str(work), "--epochs", str(epochs), "--seed", str(job["seed"]),
               "--threads", str(threads), "--batch-size", str(defaults.get("batch_size", 8)),
               "--batch-accumulation-size", str(defaults.get("batch_accumulation_size", 32)),
               "--runtime", "colab"]
    use_cuda = False
    if not args.cpu and defaults.get("cuda", True):
        gpu_check = subprocess.run(
            [sys.executable, "-c", "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"],
            cwd=repo, env=runner_env, capture_output=True, text=True, check=False,
        )
        if gpu_check.returncode == 0 and gpu_check.stdout.strip():
            use_cuda = True
            print(f"CUDA_TRAINING_DEVICE {gpu_check.stdout.strip()}", flush=True)
        else:
            print("CUDA_UNAVAILABLE_FALLBACK CPU", flush=True)
    if use_cuda:
        command.append("--cuda")
    has_checkpoint = (work / "last-model.pth").exists() or (work / "ml_training/graph_with_literals_8_GTR/last_model.pth").exists()
    if args.resume or has_checkpoint:
        command.append("--resume")
    print("TRAINING_STARTED", " ".join(command), flush=True)
    write_status(status, job=args.job, state="training", stage="training",
                 device="cuda" if use_cuda else "cpu",
                 training_started_at=datetime.now(timezone.utc).isoformat(), command=command)
    result = subprocess.run(command, cwd=repo, env=runner_env)
    write_status(status, job=args.job, state="completed" if result.returncode == 0 else "failed",
                 return_code=result.returncode)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())

