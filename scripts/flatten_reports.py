#!/usr/bin/env python3
"""
Flatten Vidur simulation reports from timestamped directories to flat qps_{X}/ layout.

Reorganizes 216 simulation runs (8 models x 3 schedulers x 9 QPS values) from
deeply nested timestamped directories into a clean, navigable flat structure.

Source structure:
    reports/baseline/{model}/{scheduler}/sim_qps_{X}/{timestamp}/
        request_metrics.csv
        config.json
        plots/
            batch_size.png
            ... (51 files total: 27 .png, 21 .csv, 3 .json)

Target structure:
    reports/baseline/{model}/{scheduler}/qps_{X}/
        request_metrics.csv
        config.json
        batch_size.png
        ... (all plot files flattened -- no plots/ subdir)

Usage:
    python scripts/flatten_reports.py
    python scripts/flatten_reports.py --base-dir reports/baseline
    python scripts/flatten_reports.py --dry-run
"""

import argparse
import shutil
import sys
from pathlib import Path

MODELS = [
    "llama3-8b", "llama3-70b", "llama2-7b", "llama2-70b",
    "codellama-34b", "phi-2", "internlm-20b", "qwen-72b",
]
SCHEDULERS = ["sarathi", "vllm", "orca"]
QPS_VALUES = ["0.5", "1", "2", "3", "5", "8", "10", "15", "20"]


def find_canonical_dir(sim_qps_dir: Path) -> Path | None:
    """Find newest timestamp dir with request_metrics.csv and non-empty plots/.

    Iterates subdirectories in reverse lexicographic order (newest first by
    YYYY-MM-DD_HH-MM-SS-* timestamp format). Prefers the first directory
    containing both request_metrics.csv and a non-empty plots/ directory.
    Falls back to the newest directory with just request_metrics.csv if none
    have non-empty plots.

    Args:
        sim_qps_dir: Path to a sim_qps_{X}/ directory containing timestamp subdirs.

    Returns:
        Path to the canonical timestamp directory, or None if no valid dir found.
    """
    if not sim_qps_dir.exists():
        return None

    fallback: Path | None = None
    for subdir in sorted(sim_qps_dir.iterdir(), reverse=True):  # newest first
        if not subdir.is_dir():
            continue
        if not (subdir / "request_metrics.csv").exists():
            continue
        # Has request_metrics.csv -- check plots/
        plots_dir = subdir / "plots"
        if plots_dir.is_dir() and any(plots_dir.iterdir()):
            return subdir  # Best match: metrics + non-empty plots
        if fallback is None:
            fallback = subdir  # Fallback: metrics only

    return fallback


def copy_run_to_flat(canonical_dir: Path, target_dir: Path, dry_run: bool) -> int:
    """Copy metrics, config, and all plot files to flat target directory.

    Copies request_metrics.csv and config.json from the canonical directory root,
    then copies all files from the plots/ subdirectory directly into the target
    directory (flattened -- no plots/ subdir in target).

    Args:
        canonical_dir: Path to the selected canonical timestamp directory.
        target_dir: Path to the flat qps_{X}/ target directory.
        dry_run: If True, print what would be copied without actually copying.

    Returns:
        Count of files copied (or would-copy in dry_run mode).
    """
    files_copied = 0

    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)

    # Copy top-level files (request_metrics.csv, config.json)
    for fname in ["request_metrics.csv", "config.json"]:
        src = canonical_dir / fname
        if src.exists():
            dst = target_dir / fname
            if dry_run:
                print(f"  [DRY RUN] Would copy {src} -> {dst}")
            else:
                shutil.copy2(src, dst)
            files_copied += 1

    # Copy all plot files flat (no plots/ subdir in target)
    plots_dir = canonical_dir / "plots"
    if plots_dir.is_dir():
        for plot_file in sorted(plots_dir.iterdir()):
            if plot_file.is_file():
                dst = target_dir / plot_file.name
                if dry_run:
                    print(f"  [DRY RUN] Would copy {plot_file} -> {dst}")
                else:
                    shutil.copy2(plot_file, dst)
                files_copied += 1

    return files_copied


def print_summary(processed: int, found: int, missing: list[str]) -> None:
    """Print a summary of the flatten operation.

    Args:
        processed: Total number of combos processed (should be 216).
        found: Number of combos with canonical matches that were copied.
        missing: List of combo path strings that had no canonical match.
    """
    print(f"\n{'=' * 60}")
    print("Flatten Summary")
    print(f"{'=' * 60}")
    print(f"Combos processed: {processed}/216")
    print(f"QPS points found: {found}")
    if missing:
        print(f"Missing combos ({len(missing)}):")
        for m in missing:
            print(f"  - {m}")
    else:
        print("Missing combos: 0 (all 216 combos found)")
    print(f"{'=' * 60}")


def main() -> None:
    """Flatten Vidur simulation reports from timestamped to flat qps_{X}/ layout."""
    parser = argparse.ArgumentParser(
        description="Flatten Vidur simulation reports from timestamped dirs to flat qps_{X}/ layout"
    )
    parser.add_argument(
        "--base-dir",
        default="reports/baseline",
        help="Base directory containing model subdirectories (default: reports/baseline)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print actions without copying files",
    )
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    if not base_dir.exists():
        print(f"ERROR: Base directory does not exist: {base_dir}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        print("[DRY RUN] No files will be copied.\n")

    processed = 0
    found = 0
    total_files = 0
    missing: list[str] = []

    for model in MODELS:
        for scheduler in SCHEDULERS:
            for qps in QPS_VALUES:
                processed += 1
                sim_qps_dir = base_dir / model / scheduler / f"sim_qps_{qps}"
                target_dir = base_dir / model / scheduler / f"qps_{qps}"

                canonical = find_canonical_dir(sim_qps_dir)
                if canonical is None:
                    combo = f"{model}/{scheduler}/sim_qps_{qps}"
                    missing.append(combo)
                    print(f"WARNING: No canonical dir found for {combo}")
                    continue

                found += 1
                prefix = "[DRY RUN] " if args.dry_run else ""
                print(f"{prefix}Selected: {canonical.name} -> {target_dir}")

                file_count = copy_run_to_flat(canonical, target_dir, args.dry_run)
                total_files += file_count

    print_summary(processed, found, missing)
    print(f"Total files {'would be ' if args.dry_run else ''}copied: {total_files}")

    if missing:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
