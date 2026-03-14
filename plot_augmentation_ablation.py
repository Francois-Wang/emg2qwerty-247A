#!/usr/bin/env python3
"""
Plot ONE augmentation ablation graph from multiple Hydra sweep directories.

Requirements satisfied:
- Run from the emg2qwerty repo root (the folder that contains ./logs and ./graphs).
- Outputs figures to ./graphs by default.
- Uses line plots (no histograms) with marker points + value annotations (like your sampling plot).
- Robustly finds submitit *_log.out files under given sweep roots.
- Infers which augmentation setting a run corresponds to using:
  1) Hydra multirun.yaml + job index (preferred for combined sweep dirs)
  2) Folder-name fallback (for single-job dirs like no_specaug/, no_temporal_jitter/)

Example:
  cd /home/shared/projects/emg2qwerty
  python plot_augmentation_ablation.py \
    --roots logs/2026-03-13/full_aug,_no_band_rotation,_no_aug \
            logs/2026-03-13/no_specaug \
            logs/2026-03-13/no_temporal_jitter \
    --output augmentation_vs_cer.png \
    --title "Ablation: augmentation vs CER"
"""

import re
import argparse
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import yaml
import matplotlib.pyplot as plt
import numpy as np

# If a sweep dir name implies a fixed order (like your combined dir),
# map job index -> label deterministically.
COMBINED_SWEEP_JOB_LABELS = {
    "full_aug,_no_band_rotation,_no_aug": {
        0: "Full aug",
        1: "No band rot",
        2: "No aug",
    }
}

def get_submitit_jobid_from_path(log_path: Path, multirun_root: Path) -> Optional[int]:
    """
    If log is in .../submitit_logs/<jobid>/<jobid>_0_log.out, return <jobid>.
    """
    try:
        rel = log_path.relative_to(multirun_root)
    except ValueError:
        return None
    parts = rel.parts
    if "submitit_logs" not in parts:
        return None
    i = parts.index("submitit_logs")
    if i + 1 >= len(parts):
        return None
    jobid_str = parts[i + 1]
    if jobid_str.isdigit():
        return int(jobid_str)
    return None


def job_index_from_submitit_jobid(multirun_root: Path, jobid: int) -> Optional[int]:
    """
    Map submitit job id -> hydra job index by sorted numeric submitit jobid dirs.
    """
    sdir = multirun_root / "submitit_logs"
    if not sdir.exists():
        return None
    jobids = []
    for p in sdir.iterdir():
        if p.is_dir() and p.name.isdigit():
            jobids.append(int(p.name))
    jobids.sort()
    try:
        return jobids.index(jobid)
    except ValueError:
        return None

# -----------------------------
# Metrics parsing
# -----------------------------
def parse_final_val_test(log_path: Path) -> dict:
    """Parse final val/test tables or dict dump for CER and loss."""
    result = {}
    table_pattern = re.compile(
        r"[\|\u2502]\s*(val|test)/(CER|loss)\s*[\|\u2502]?\s*([\d.]+)"
    )
    dict_pattern = re.compile(r"['\"]?(val|test)/(CER|loss)['\"]?\s*:\s*([\d.]+)")
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = table_pattern.search(line) or dict_pattern.search(line)
            if m:
                key = f"{m.group(1)}/{m.group(2)}"
                result[key] = float(m.group(3))
    return result


# -----------------------------
# Hydra multirun parsing
# -----------------------------
LABEL_MAP = {
    "full_aug": "Full aug",
    "no_specaug": "No SpecAug",
    "no_temporal_jitter": "No jitter",
    "no_band_rotation": "No band rot",
    "no_aug": "No aug",
}

# Desired left->right order in the final plot (matching your narrative)
PLOT_ORDER = ["No aug", "No band rot", "No jitter", "No SpecAug", "Full aug"]
MODE_ORDERS = {
    "augmentation": ["No aug", "No band rot", "No jitter", "No SpecAug", "Full aug"],
    # channels per band (you swept 16,8,4,2,1) — plot low→high or high→low; pick one
    "channels": ["1", "2", "4", "8", "16"],
    "sessions": ["1", "2", "4", "8", "all"],
}

def sort_labels_for_mode(mode: str, labels: List[str]) -> List[str]:
    order = MODE_ORDERS.get(mode, [])
    if order:
        return [l for l in order if l in labels]
    return sorted(labels)


def read_text_head(path: Path, max_bytes: int = 200_000) -> str:
    # read only the beginning (config is always near the top)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read(max_bytes)

def label_from_log_text(mode: str, log_path: Path) -> Optional[str]:
    txt = read_text_head(log_path)

    if mode == "channels":
        # matches either:
        # mask_electrodes:\n  ...\n  num_channels_per_band: 8
        m = re.search(r"mask_electrodes:\s*\n(?:[ \t].*\n)*?[ \t]*num_channels_per_band:\s*(\d+)", txt)
        if m:
            return str(int(m.group(1)))

        # fallback if your config prints it flat
        m = re.search(r"mask_electrodes\.num_channels_per_band\s*[:=]\s*(\d+)", txt)
        if m:
            return str(int(m.group(1)))
        return None

    if mode == "sessions":
        # user: single_user_4sess OR user: single_user
        m = re.search(r"^\s*user:\s*([^\s]+)\s*$", txt, flags=re.MULTILINE)
        if m:
            u = m.group(1).strip()
            if u == "single_user":
                return "all"
            m2 = re.search(r"_([0-9]+)sess$", u)
            if m2:
                return str(int(m2.group(1)))
        return None

    return None


def parse_overrides_for_job(multirun_yaml: Path, job_idx: int) -> Optional[List[str]]:
    try:
        data = yaml.safe_load(multirun_yaml.read_text())
    except Exception:
        return None

    overrides = find_overrides_list(data)
    if overrides is None or not (0 <= job_idx < len(overrides)):
        return None

    job_overrides = overrides[job_idx]
    if not isinstance(job_overrides, list):
        return None
    return [o for o in job_overrides if isinstance(o, str)]


def label_from_overrides(mode: str, job_overrides: List[str]) -> Optional[str]:
    # --- augmentation (your existing logic) ---
    if mode == "augmentation":
        for o in job_overrides:
            if o.startswith("transforms="):
                tval = o.split("=", 1)[1].strip()
                lab = normalize_aug_label(tval)
                if lab:
                    return lab
        return None

    # --- channels ---
    if mode == "channels":
        for o in job_overrides:
            if o.startswith("mask_electrodes.num_channels_per_band="):
                k = o.split("=", 1)[1].strip()
                # you want labels like 1,2,4,8,16
                return str(int(k))
        return None

    # --- sessions ---
    if mode == "sessions":
        for o in job_overrides:
            if o.startswith("user="):
                u = o.split("=", 1)[1].strip()
                if u == "single_user":
                    return "all"
                m = re.search(r"_([0-9]+)sess$", u)
                if m:
                    return str(int(m.group(1)))
        return None

    return None

def normalize_aug_label(transforms_value: str) -> Optional[str]:
    parts = [p.strip() for p in transforms_value.split(",")]
    for p in parts:
        if p in LABEL_MAP:
            return LABEL_MAP[p]
    return None


def find_multirun_root(log_path: Path) -> Optional[Path]:
    """Walk upwards to find a directory containing multirun.yaml."""
    for p in [log_path.parent] + list(log_path.parents):
        if (p / "multirun.yaml").exists():
            return p
    return None


def get_job_index_from_path(log_path: Path, multirun_root: Path) -> Optional[int]:
    """
    For logs under:
      <root>/job2_.../submitit_logs/<id>/<id>_0_log.out
    extract job index (2).
    """
    try:
        rel = log_path.relative_to(multirun_root)
    except Exception:
        return None
    for part in rel.parts:
        m = re.match(r"job(\d+)_", part)
        if m:
            return int(m.group(1))
    return None


def find_overrides_list(data) -> Optional[List[List[str]]]:
    """
    Hydra multirun.yaml formats vary.
    We want: overrides[job_idx] -> list[str] overrides for that job.
    """
    if isinstance(data, dict):
        if isinstance(data.get("overrides"), list):
            return data["overrides"]
        hydra = data.get("hydra")
        if isinstance(hydra, dict):
            if isinstance(hydra.get("overrides"), list):
                return hydra["overrides"]
            sweeper = hydra.get("sweeper")
            if isinstance(sweeper, dict) and isinstance(sweeper.get("overrides"), list):
                return sweeper["overrides"]
    return None


def parse_transforms_from_multirun(multirun_yaml: Path, job_idx: int) -> Optional[str]:
    """Load multirun.yaml and read transforms=... for a given job index."""
    try:
        data = yaml.safe_load(multirun_yaml.read_text())
    except Exception:
        return None

    overrides = find_overrides_list(data)
    if overrides is None or not (0 <= job_idx < len(overrides)):
        return None

    job_overrides = overrides[job_idx]
    if not isinstance(job_overrides, list):
        return None

    for o in job_overrides:
        if isinstance(o, str) and o.startswith("transforms="):
            return o.split("=", 1)[1].strip()
    return None


def infer_aug_label_from_log(mode: str, log_path: Path) -> Optional[str]:
    """
    Returns one of the 5 augmentation labels based on:
    1) multirun.yaml + job index (preferred)
    2) folder name fallback for single-job dirs (no_specaug/, no_temporal_jitter/, etc.)
    """

    # Special case: your combined augmentation sweep shortcut
    if mode == "augmentation":
        for parent in log_path.parents:
            name = parent.name
            if name in COMBINED_SWEEP_JOB_LABELS:
                multirun_root = parent
                job_idx = get_job_index_from_path(log_path, multirun_root)
                if job_idx is None:
                    jobid = get_submitit_jobid_from_path(log_path, multirun_root)
                    if jobid is not None:
                        job_idx = job_index_from_submitit_jobid(multirun_root, jobid)
                if job_idx is not None:
                    lab = COMBINED_SWEEP_JOB_LABELS[name].get(job_idx)
                    if lab:
                        return lab

    # General: read overrides for this job from multirun.yaml
    multirun_root = find_multirun_root(log_path)
    if multirun_root is not None:
        job_idx = get_job_index_from_path(log_path, multirun_root)
        if job_idx is None:
            jobid = get_submitit_jobid_from_path(log_path, multirun_root)
            if jobid is not None:
                job_idx = job_index_from_submitit_jobid(multirun_root, jobid)

        if job_idx is not None:
            job_overrides = parse_overrides_for_job(multirun_root / "multirun.yaml", job_idx)
            if job_overrides:
                lab = label_from_overrides(mode, job_overrides)
                if lab:
                    return lab

    # Fallbacks only make sense for augmentation (named dirs like no_specaug/)
    if mode == "augmentation":
        for part in log_path.parts:
            if part in LABEL_MAP:
                return LABEL_MAP[part]

    # FINAL fallback: parse from the printed Config inside the .log.out
    lab = label_from_log_text(mode, log_path)
    if lab is not None:
        return lab

    return None


# -----------------------------
# Crawling
# -----------------------------
def collect_logs(roots: List[Path]) -> List[Path]:
    """
    Collect submitit log outs under provided sweep roots.
    We restrict to *_log.out to avoid other .out files.
    """
    logs: List[Path] = []
    for r in roots:
        logs.extend(r.rglob("*_log.out"))
    # De-dup and sort
    return sorted(set(logs))


# -----------------------------
# Plotting (line plot, like sampling graph)
# -----------------------------
def plot_line_ablation(
    labels: List[str],
    val_cer: List[float],
    test_cer: List[float],
    title: str,
    out_path: Path,
) -> None:
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_title(title)
    ax.plot(x, val_cer, marker="o", label="Val CER")
    ax.plot(x, test_cer, marker="o", label="Test CER")

    ax.set_ylabel("CER (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.grid(alpha=0.3)
    ax.legend()

    # annotate points (horizontal separation: val left, test right)
    for xi, v in zip(x, val_cer):
        if np.isfinite(v):
            ax.annotate(
                f"{v:.1f}",
                (xi, v),
                textcoords="offset points",
                xytext=(-6, -8),   # left + slightly up
                ha="right",
                va="bottom",
                fontsize=9,
            )

    for xi, v in zip(x, test_cer):
        if np.isfinite(v):
            ax.annotate(
                f"{v:.1f}",
                (xi, v),
                textcoords="offset points",
                xytext=(8, 4),    # right + slightly up
                ha="left",
                va="bottom",
                fontsize=9,
            )

    # Add headroom so annotations don't hit the top border
    ymax = np.nanmax(val_cer + test_cer)
    ymin = np.nanmin(val_cer + test_cer)
    pad = max(0.5, 0.08 * (ymax - ymin))  # at least 0.5 CER points
    ax.set_ylim(ymin - 0.5*pad, ymax + pad)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["augmentation", "channels", "sessions"], default="augmentation")
    ap.add_argument(
        "--roots",
        nargs="+",
        required=True,
        help="One or more sweep dirs to search (relative to repo root is fine).",
    )
    ap.add_argument(
        "-o",
        "--output",
        default="augmentation_vs_cer.png",
        help="Output filename (saved under ./graphs unless a path is given).",
    )
    ap.add_argument("--title", default="Ablation: augmentation vs CER")
    args = ap.parse_args()

    # Assume you run this from the emg2qwerty repo root
    repo_root = Path.cwd()
    graphs_dir = repo_root / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    roots = [Path(p) if Path(p).is_absolute() else (repo_root / p) for p in args.roots]
    for r in roots:
        if not r.exists():
            raise SystemExit(f"Root not found: {r}")

    log_paths = collect_logs(roots)
    if not log_paths:
        raise SystemExit("No *_log.out files found under provided roots.")

    # For each augmentation label, keep the best run (lowest val/CER)
    best: Dict[str, Tuple[float, float, Path]] = {}
    # label -> (val_cer, test_cer, path)

    for lp in log_paths:
        label = infer_aug_label_from_log(args.mode, lp)
        if label is None:
            continue

        m = parse_final_val_test(lp)
        val_cer = m.get("val/CER", float("nan"))
        test_cer = m.get("test/CER", float("nan"))
        if not np.isfinite(val_cer) or not np.isfinite(test_cer):
            continue

        if label not in best or val_cer < best[label][0]:
            best[label] = (val_cer, test_cer, lp)

    # Order and filter to what we have
    labels = sort_labels_for_mode(args.mode, list(best.keys()))
    if not labels:
        raise SystemExit(
            "No augmentation-labeled runs found. "
            "Check that your roots include the multirun.yaml sweep dir and/or named dirs."
        )

    val_cer = [best[l][0] for l in labels]
    test_cer = [best[l][1] for l in labels]

    print("Picked runs (best val/CER per setting):")
    for l in labels:
        v, t, p = best[l]
        print(f"  {l:12s} val/CER={v:.3f} test/CER={t:.3f}  ({p})")

    # Output path handling:
    # - if user supplies a path with a parent, respect it
    # - else write into ./graphs/<output>
    out = Path(args.output)
    if out.parent == Path("."):
        out = graphs_dir / out
    elif not out.is_absolute():
        out = repo_root / out

    plot_line_ablation(labels, val_cer, test_cer, args.title, out)


if __name__ == "__main__":
    main()