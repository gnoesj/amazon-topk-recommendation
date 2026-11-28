"""Run KwonYeongHun's V13 package from an isolated, pinned worktree.

This launcher does not reimplement or modify V13.  It verifies the exact source
commit, supplies this machine's competition data path, and exposes three safe
phases:

* smoke: end-to-end environment/flow test on a tiny sample.
* gate:  exact three-fold V12 versus V13 candidate comparison, then stop.
* full:  resume the original package after a successful gate and create CSVs.

The split lets us avoid spending 17+ hours before FREEDOM-R has demonstrated a
local gain.  ``full`` deliberately requires at least 150 GB free, matching the
upstream package's documented requirement.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


PINNED_COMMIT = "eabf76e9e4bbd0a55f84c47b53fc19040c3be235"
DEFAULT_WORKTREE = Path("/home/chan/DataScience/DataMining_TeamProject_v13")
DEFAULT_DATA = Path("/home/chan/DataScience/ssu-data-science-amazon-top-k-recommendation")
EXTMEM_PATCH = Path(__file__).resolve().parents[1] / "patches" / "zobbo0408_v13_extmem.patch"
REQUIRED_DATA = (
    "train.csv",
    "test.csv",
    "item_meta.jsonl",
    "train_reviews.jsonl",
    "sample_submission.csv",
)
REQUIRED_MODULES = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "torch",
    "xgboost",
    "lightgbm",
    "sentence_transformers",
    "transformers",
    "cupy",
)


def run(command: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    print("[run]", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def build_rest_complete(root: Path) -> bool:
    """Whether all P-fold/test candidates needed after build_rest exist."""
    folds = root / "outputs" / "V13" / "folds"
    required = [folds / f"test_{half}.pkl" for half in "AB"]
    required += [folds / f"o{seed}_{half}.pkl" for seed in range(16, 24) for half in "AB"]
    return all(path.is_file() for path in required)


def ensure_extmem_patch(root: Path, package: Path) -> None:
    """Apply the tracked RTX 3060 external-memory patch when needed."""
    ranker = package / "ranker.py"
    final = package / "final13.py"
    if all("ExtMemQuantileDMatrix" in path.read_text(encoding="utf-8") for path in (ranker, final)):
        print("[patch] RTX 3060 external-memory patch already applied", flush=True)
        return
    if not EXTMEM_PATCH.is_file():
        raise SystemExit(f"External-memory patch is missing: {EXTMEM_PATCH}")
    try:
        subprocess.run(
            ["git", "-C", str(root), "apply", "--check", str(EXTMEM_PATCH)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(root), "apply", str(EXTMEM_PATCH)],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            "V13 external-memory patch could not be applied. "
            "Check that the pinned worktree has no conflicting source edits."
        ) from exc
    print(f"[patch] applied {EXTMEM_PATCH}", flush=True)


def verify(args: argparse.Namespace) -> tuple[Path, Path, dict[str, str]]:
    root = args.worktree.resolve()
    data = args.data_dir.resolve()
    package = root / "scripts" / "V13_FreedomRCandidates"
    if not package.is_dir():
        raise SystemExit(f"V13 package not found: {package}")

    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != PINNED_COMMIT:
        raise SystemExit(
            f"Wrong V13 source commit: {commit}\nExpected: {PINNED_COMMIT}"
        )

    ensure_extmem_patch(root, package)

    missing = [name for name in REQUIRED_DATA if not (data / name).is_file()]
    if missing:
        raise SystemExit(f"Missing competition data in {data}: {missing}")

    for module in REQUIRED_MODULES:
        try:
            __import__(module)
        except Exception as exc:
            raise SystemExit(f"Missing dependency {module}: {exc}") from exc

    try:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("CUDA GPU is not available to PyTorch")
        props = torch.cuda.get_device_properties(0)
        print(
            f"[gpu] {props.name}, {props.total_memory / 2**30:.1f} GiB",
            flush=True,
        )
    except ImportError as exc:
        raise SystemExit("PyTorch is not installed") from exc

    free_gib = shutil.disk_usage(root).free / 2**30
    resumed = args.mode == "full" and build_rest_complete(root)
    required_gib = {
        "smoke": 10.0,
        "gate": 40.0,
        # A fresh full build needs 150 GiB.  Once build_rest is complete,
        # local/final prediction caches need far less additional space.
        "full": 35.0 if resumed else 150.0,
    }[args.mode]
    print(f"[disk] free={free_gib:.1f} GiB required={required_gib:.0f} GiB", flush=True)
    if free_gib < required_gib:
        raise SystemExit(
            f"Insufficient disk for {args.mode}: {free_gib:.1f} GiB free, "
            f"{required_gib:.0f} GiB required"
        )

    env = dict(os.environ)
    env.update(
        DATA_DIR=str(data),
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    env.pop("V13_SMOKE", None)
    env.pop("V13_FORCE", None)
    print(f"[source] {commit}", flush=True)
    print(f"[data] {data}", flush=True)
    if resumed:
        print("[resume] build_rest outputs complete; restarting from local", flush=True)
    return root, package, env


def smoke(root: Path, package: Path, env: dict[str, str]) -> None:
    run([sys.executable, "-u", str(package / "run_v13.py"), "--smoke"], cwd=root, env=env)


def gate(root: Path, package: Path, env: dict[str, str]) -> None:
    # The upstream check_env requires 150 GB because it assumes a full run.
    # This launcher already checked the smaller gate-only capacity above.
    steps = (
        ("prep_embeddings", [sys.executable, "-u", str(package / "prep_embeddings.py")]),
        (
            "build_gate",
            [sys.executable, "-u", str(package / "v13_build.py"), "--stage", "gate"],
        ),
        ("gate", [sys.executable, "-u", str(package / "v13_gate.py")]),
    )
    for name, command in steps:
        print(f"[stage] {name}", flush=True)
        run(command, cwd=root, env=env)

    result_path = root / "outputs" / "V13" / "gate.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    print(
        "[gate-result] "
        f"V12={result['recall_v12']:.5f} "
        f"V13={result['recall_v13']:.5f} "
        f"gain={result['rel_gain']:+.2%} go={result['go']}",
        flush=True,
    )


def full(root: Path, package: Path, env: dict[str, str], args: argparse.Namespace) -> None:
    gate_path = root / "outputs" / "V13" / "gate.json"
    if not gate_path.is_file():
        raise SystemExit("Run --mode gate first; outputs/V13/gate.json is missing")
    decision = json.loads(gate_path.read_text(encoding="utf-8"))
    if not decision.get("go", False) and not args.force:
        raise SystemExit("V13 failed the +0.6% gate. Use --force only if intentionally overriding it")

    start = "local" if build_rest_complete(root) else "build_rest"
    command = [sys.executable, "-u", str(package / "run_v13.py"), "--from", start]
    if args.force:
        command.append("--force")
    if args.v3 is not None:
        command.extend(["--v3", str(args.v3.resolve())])
    run(command, cwd=root, env=env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "gate", "full"), required=True)
    parser.add_argument("--worktree", type=Path, default=DEFAULT_WORKTREE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--v3", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root, package, env = verify(args)
    if args.mode == "smoke":
        smoke(root, package, env)
    elif args.mode == "gate":
        gate(root, package, env)
    else:
        full(root, package, env, args)


if __name__ == "__main__":
    main()
