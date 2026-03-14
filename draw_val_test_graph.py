#!/usr/bin/env python3
"""Plot val/test CER comparison from emg2qwerty .out logs.

This script is intentionally zero-argument (besides optional output/title)
and auto-loads logs from:
  project/emg2qwerty/logs/<run_name>/*.out
for a fixed list of run names.
"""

import re
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_final_val_test(log_path: str) -> dict:
    """Parse final tables/dict for val/test CER (and loss if present)."""
    result = {}
    # Table uses Unicode box-drawing char (U+2502), not ASCII |
    table_pattern = re.compile(r"[\|\u2502]\s*(val|test)/(CER|loss)\s*[\|\u2502]?\s*([\d.]+)")
    # Fallback: Python dict dump line e.g. "'val/CER': 15.75..."
    dict_pattern = re.compile(r"['\"]?(val|test)/(CER|loss)['\"]?\s*:\s*([\d.]+)")
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = table_pattern.search(line) or dict_pattern.search(line)
            if m:
                key = f"{m.group(1)}/{m.group(2)}"
                result[key] = float(m.group(3))
    return result


def stem_to_label(stem: str) -> str:
    """Convert log filename stem to a readable label."""
    return stem.replace("_", " ").title()

def run_to_label(run_name: str) -> str:
    """Convert run folder name to a readable label."""
    return run_name.replace("_", " ").title()


def main():
    parser = argparse.ArgumentParser(
        description="Plot val/test CER comparison from fixed emg2qwerty logs folders"
    )
    parser.add_argument("-o", "--output", type=str, default=None, help="Output figure path")
    parser.add_argument("--title", type=str, default=None, help="Figure suptitle")
    args = parser.parse_args()

    # Architecture name (from path) -> display label on graph (_windowed omitted)
    ARCH_TO_LABEL = {
        "bigru_windowed": "Bigru",
        "bilstm_windowed": "Bilstm",
        "flash_attention_windowed": "Flash attention",
        "hybrid_windowed": "Hybrid",
        "linear_attention_windowed": "Linear attention",
        "subsample_transformer_windowed": "Subsample transformer",
        "unilstm_windowed": "Unilstm",
    }

    # Fixed set of relative paths to .out log files (relative to this script's folder)
    log_files = [
        Path("logs/2026-03-12/bigru_windowed/submitit_logs/16318/16318_0_log.out"),
        Path("logs/2026-03-12/bilstm_windowed/submitit_logs/289726/289726_0_log.out"),
        Path("logs/2026-03-12/flash_attention_windowed/submitit_logs/164115/164115_0_log.out"),
        Path("logs/2026-03-12/hybrid_windowed/submitit_logs/135128/135128_0_log.out"),
        Path("logs/2026-03-12/linear_attention_windowed/submitit_logs/64300/64300_0_log.out"),
        Path("logs/2026-03-12/subsample_transformer_windowed/submitit_logs/233222/233222_0_log.out"),
        Path("logs/2026-03-12/unilstm_windowed/submitit_logs/91723/91723_0_log.out"),
    ]

    base_dir = Path(__file__).resolve().parent
    log_paths = [base_dir / p for p in log_files]
    for p in log_paths:
        if not p.exists():
            raise SystemExit(f"Log file not found: {p}")

    # Label each bar by architecture (path segment e.g. logs/2026-03-12/<arch>/...)
    labels = [ARCH_TO_LABEL[p.parts[2]] for p in log_files]
    colors = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]
    bar_colors = [colors[i % len(colors)] for i in range(len(log_paths))]

    val_cer = []
    test_cer = []
    for log_path in log_paths:
        m = parse_final_val_test(str(log_path))
        val_cer.append(m.get("val/CER", float("nan")))
        test_cer.append(m.get("test/CER", float("nan")))

    if not any(np.isfinite(val_cer + test_cer)):
        raise SystemExit("No val/test CER metrics found in any log.")

    x = np.arange(len(labels))
    fig, (ax_val, ax_test) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    fig.suptitle(args.title or "CER comparison (lower is better)", fontsize=12)

    # Validation CER
    bars = ax_val.bar(x, val_cer, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax_val.set_ylabel("CER (%)")
    ax_val.set_title("Validation CER")
    ax_val.set_xticks(x)
    ax_val.set_xticklabels(labels, rotation=20, ha="right")
    ax_val.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, val_cer):
        if np.isfinite(v):
            ax_val.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.15,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    # Test CER
    bars = ax_test.bar(x, test_cer, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax_test.set_title("Test CER")
    ax_test.set_xticks(x)
    ax_test.set_xticklabels(labels, rotation=20, ha="right")
    ax_test.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, test_cer):
        if np.isfinite(v):
            ax_test.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.15,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])

    graphs_dir = Path(__file__).resolve().parent / "emg2qwerty" / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else graphs_dir / "cer_val_test_comparison.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
