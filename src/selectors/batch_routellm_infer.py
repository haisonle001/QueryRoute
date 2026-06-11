#!/usr/bin/env python3
"""
Run RouteLLM-style router inference over DL and/or BEIR datasets and save logs.

This is a small orchestration wrapper around routellm_infer_evaluate.py. It
keeps the single-dataset evaluator unchanged, but makes the common batch runs
repeatable and writes stdout/stderr into ce_data/router/logs.

Examples:
  python batch_routellm_infer.py --suite dl --checkpoint-set beir2
  python batch_routellm_infer.py --suite beir --checkpoint-set beir
  python batch_routellm_infer.py --datasets trec2019 dlhard --dry-run
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Tuple


ROUTER_DIR = Path(__file__).resolve().parent

DL_DATASETS = ["trec2019", "dlhard", "trec2020"]
BEIR_DATASETS = [
    "arguana",
    "dbpedia-entity",
    "fiqa",
    "scifact",
    "trec-covid",
    "trec-news",
]


def _model_slug(model_name: str) -> str:
    return (
        model_name.replace("/", "__")
        .replace(":", "_")
        .replace(" ", "_")
        .replace(".", "_")
    )


def _dataset_label(dataset: str, beir_name: Optional[str]) -> str:
    if dataset == "beir":
        if not beir_name:
            raise ValueError("beir_name is required when dataset='beir'")
        return beir_name
    if dataset == "trec2019":
        return "trecdl2019"
    if dataset == "trec2020":
        return "trecdl2020"
    return dataset


def expand_jobs(args: argparse.Namespace) -> List[Tuple[str, Optional[str]]]:
    jobs: List[Tuple[str, Optional[str]]] = []

    for suite in args.suite:
        if suite == "dl":
            jobs.extend((name, None) for name in DL_DATASETS)
        elif suite == "beir":
            jobs.extend(("beir", name) for name in BEIR_DATASETS)
        elif suite == "all":
            jobs.extend((name, None) for name in DL_DATASETS)
            jobs.extend(("beir", name) for name in BEIR_DATASETS)
        else:
            raise ValueError(f"Unknown suite: {suite}")

    for dataset in args.datasets:
        if dataset in BEIR_DATASETS:
            jobs.append(("beir", dataset))
        else:
            jobs.append((dataset, None))

    for beir_name in args.beir_datasets:
        jobs.append(("beir", beir_name))

    # Preserve order while removing duplicates.
    seen = set()
    deduped: List[Tuple[str, Optional[str]]] = []
    for job in jobs:
        if job in seen:
            continue
        seen.add(job)
        deduped.append(job)
    return deduped


def router_dirs(checkpoint_set: str, routers: Iterable[str]) -> List[Path]:
    root = ROUTER_DIR / "checkpoints" / checkpoint_set
    return [root / router for router in routers]


def build_command(
    dataset: str,
    beir_name: Optional[str],
    args: argparse.Namespace,
) -> List[str]:
    cmd = [
        sys.executable,
        str(ROUTER_DIR / "routellm_infer_evaluate.py"),
        "--dataset",
        dataset,
        "--model",
        args.model,
        "--judge",
        args.judge,
        "--embedding-model",
        args.embedding_model,
        "--embedding-batch-size",
        str(args.embedding_batch_size),
        "--output-dir",
        str(args.output_dir),
        "--seed",
        str(args.seed),
    ]

    if beir_name:
        cmd.extend(["--beir-dataset-name", beir_name])

    label = _dataset_label(dataset, beir_name)
    cache_path = args.embedding_cache_dir / f"{label}_{_model_slug(args.embedding_model)}.npy"
    cmd.extend(["--embedding-cache", str(cache_path)])

    for rdir in router_dirs(args.checkpoint_set, args.routers):
        cmd.extend(["--router-dir", str(rdir)])

    return cmd


def write_log_header(log_file, cmd: List[str], label: str, args: argparse.Namespace) -> None:
    log_file.write("=" * 100 + "\n")
    log_file.write(f"Batch RouteLLM inference log: {label}\n")
    log_file.write(f"Started: {datetime.now().isoformat(timespec='seconds')}\n")
    log_file.write(f"Working directory: {ROUTER_DIR}\n")
    log_file.write(f"Checkpoint set: {args.checkpoint_set}\n")
    log_file.write(f"Routers: {', '.join(args.routers)}\n")
    log_file.write("Command:\n")
    log_file.write("  " + " ".join(shlex.quote(part) for part in cmd) + "\n")
    log_file.write("=" * 100 + "\n\n")
    log_file.flush()


def run_job(dataset: str, beir_name: Optional[str], args: argparse.Namespace) -> int:
    label = _dataset_label(dataset, beir_name)
    log_path = args.log_dir / f"{label}_router_{args.checkpoint_set}.log"
    cmd = build_command(dataset, beir_name, args)

    if args.dry_run:
        print(f"[dry-run] {label}: {' '.join(shlex.quote(part) for part in cmd)}")
        print(f"[dry-run] log: {log_path}")
        return 0

    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.embedding_cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[run] {label} -> {log_path}")
    with log_path.open("w", encoding="utf-8") as log_file:
        write_log_header(log_file, cmd, label, args)
        proc = subprocess.run(
            cmd,
            cwd=str(ROUTER_DIR),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        log_file.write("\n" + "=" * 100 + "\n")
        log_file.write(f"Finished: {datetime.now().isoformat(timespec='seconds')}\n")
        log_file.write(f"Exit code: {proc.returncode}\n")
    return proc.returncode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch runner for routellm_infer_evaluate.py with log capture."
    )
    parser.add_argument(
        "--suite",
        choices=["dl", "beir", "all"],
        action="append",
        default=[],
        help="Named dataset suite to run. Can be passed multiple times.",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=[],
        help=(
            "Specific datasets. Use trec2019, dlhard, trec2020, or a BEIR "
            "name such as scifact/arguana."
        ),
    )
    parser.add_argument(
        "--beir-datasets",
        nargs="*",
        default=[],
        help="Specific BEIR dataset names to run.",
    )
    parser.add_argument(
        "--checkpoint-set",
        default="beir2",
        help="Subdirectory under ce_data/router/checkpoints, e.g. beir or beir2.",
    )
    parser.add_argument(
        "--routers",
        nargs="+",
        default=["sw_ranking", "mf", "bert"],
        help="Router checkpoint names under the checkpoint set.",
    )
    parser.add_argument("--model", default="Qwen2.5-7B-Instruct")
    parser.add_argument("--judge", default="deepseek")
    parser.add_argument("--embedding-model", default="BAAI/bge-large-en")
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROUTER_DIR / "results")
    parser.add_argument("--log-dir", type=Path, default=ROUTER_DIR / "logs")
    parser.add_argument(
        "--embedding-cache-dir",
        type=Path,
        default=ROUTER_DIR / "results" / "embedding_cache",
    )
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if not args.suite and not args.datasets and not args.beir_datasets:
        args.suite = ["dl"]

    missing = [str(p) for p in router_dirs(args.checkpoint_set, args.routers) if not p.exists()]
    if missing:
        parser.error("Missing router checkpoint(s): " + ", ".join(missing))

    return args


def main() -> int:
    args = parse_args()
    jobs = expand_jobs(args)
    if not jobs:
        print("No jobs selected.")
        return 0

    failures = []
    for dataset, beir_name in jobs:
        code = run_job(dataset, beir_name, args)
        if code != 0:
            failures.append((_dataset_label(dataset, beir_name), code))
            if not args.dry_run:
                print(f"[fail] {_dataset_label(dataset, beir_name)} exited with {code}")

    if failures:
        print("Failures:")
        for label, code in failures:
            print(f"  {label}: exit {code}")
        return 1

    print(f"Completed {len(jobs)} job(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
