# #!/usr/bin/env python3
# """
# Plot ablation study results from emg2qwerty Hydra/submitit logs.

# What it does
# - Recursively finds all submitit .out files named "*_log.out" under a logs root.
# - Parses final val/test metrics (CER, loss) from each log.
# - Infers ablation setting from the path (Hydra override dirname & folder names).
# - Produces:
#   1) augmentation ablation bar plot
#   2) channel-count sweep line plot
#   3) one-wrist-only (left vs right) bar plot
#   4) training-data sweep (sessions) line plot
#   5) sampling-rate sweep line plot
# - Writes a CSV summary for all discovered runs.

# Usage examples
# 1) Point at your top logs dir:
#    python plot_ablations.py --root /home/shared/projects/emg2qwerty/logs --outdir ./graphs

# 2) Point at a specific experiment folder (e.g., your "ablations" folder):
#    python plot_ablations.py --root /path/to/your/ablations --outdir ./graphs

# Notes
# - This assumes your submitit logs are named "*_log.out" (as in 389470_0_log.out).
# - It uses ONLY what is in the .out logs + directory names (no pkl required).
# """

# import re
# import csv
# import argparse
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Optional, Dict, List, Tuple

# import numpy as np
# import matplotlib.pyplot as plt


# # -------------------------
# # Parsing metrics from logs
# # -------------------------

# def parse_final_val_test(log_path: Path) -> dict:
#     """
#     Parse final 'Validate metric' and 'Test metric' tables (and/or dict dump)
#     for val/CER, val/loss, test/CER, test/loss.
#     """
#     result = {}
#     # Table uses Unicode box drawing chars in some terminals, and also pipes
#     table_pattern = re.compile(r"[\|\u2502]\s*(val|test)/(CER|loss)\s*[\|\u2502]?\s*([\d.]+)")
#     dict_pattern = re.compile(r"['\"]?(val|test)/(CER|loss)['\"]?\s*:\s*([\d.]+)")

#     with open(log_path, "r", encoding="utf-8", errors="replace") as f:
#         for line in f:
#             m = table_pattern.search(line)
#             if m:
#                 key = f"{m.group(1)}/{m.group(2)}"
#                 result[key] = float(m.group(3))
#                 continue
#             m = dict_pattern.search(line)
#             if m:
#                 key = f"{m.group(1)}/{m.group(2)}"
#                 result[key] = float(m.group(3))

#     return result


# # -----------------------------------
# # Infer ablation setting from log path
# # -----------------------------------

# @dataclass
# class RunRecord:
#     log_path: Path
#     label: str
#     group: str  # which ablation bucket
#     x: Optional[float]  # numeric x for line plots
#     val_cer: float
#     test_cer: float
#     val_loss: float
#     test_loss: float


# def _extract_from_path(path_str: str, patterns: List[Tuple[str, str]]) -> Optional[str]:
#     """
#     Try multiple regex patterns; return first match group's value.
#     patterns: list of (name, regex) where regex has one capturing group.
#     """
#     for _, pat in patterns:
#         m = re.search(pat, path_str)
#         if m:
#             return m.group(1)
#     return None


# def infer_ablation_group_and_label(log_path: Path) -> Tuple[Optional[str], Optional[str], Optional[float]]:
#     """
#     Returns (group, label, x).
#     group: one of {"augmentation","channels","band","sessions","sampling"} or None if unknown.
#     label: pretty label for bar plots
#     x: numeric value for line plots where applicable
#     """
#     p = str(log_path)

#     # ---- 1) augmentation ablation ----
#     # examples: transforms=full_aug / transforms=no_specaug / transforms=no_temporal_jitter / transforms=no_band_rotation / transforms=no_aug
#     aug = _extract_from_path(
#         p,
#         [
#             ("transforms", r"transforms=([^,/]+)"),
#             ("folder_full_aug", r"[\\/](full_aug(?:[^\\/]*))[\\/]"),
#             ("folder_no_specaug", r"[\\/](no_specaug)[\\/]"),
#             ("folder_no_temporal_jitter", r"[\\/](no_temporal_jitter)[\\/]"),
#         ],
#     )
#     # But many runs include multiple transforms; we want the *single* one when running ablation.
#     # If multiple like "full_aug,no_specaug,...", the override dirname might show the chosen one;
#     # still, the folder name often captures it.
#     if aug and aug in {"full_aug", "no_specaug", "no_temporal_jitter", "no_band_rotation", "no_aug"}:
#         label_map = {
#             "full_aug": "Full aug",
#             "no_specaug": "No SpecAug",
#             "no_temporal_jitter": "No jitter",
#             "no_band_rotation": "No band rot",
#             "no_aug": "No aug",
#         }
#         return ("augmentation", label_map.get(aug, aug), None)

#     # ---- 2) channel count sweep ----
#     # example override: mask_electrodes.num_channels_per_band=8
#     ch = _extract_from_path(
#         p,
#         [
#             ("mask_num", r"mask_electrodes\.num_channels_per_band=([0-9]+)"),
#             ("folder_channels", r"[\\/]channels=([0-9,]+)[\\/]"),  # not numeric itself; ignore for x
#         ],
#     )
#     if ch and ch.isdigit():
#         k = int(ch)
#         # total channels = 2 bands * k (except wrist-only tests handled separately)
#         return ("channels", f"{2*k} ch total ({k}/band)", float(2 * k))

#     # ---- 3) band left/right only ----
#     # example override: mask_electrodes.band=left/right OR folder band=left/right
#     band = _extract_from_path(
#         p,
#         [
#             ("mask_band", r"mask_electrodes\.band=(left|right)"),
#             ("folder_band", r"[\\/]band=(left|right)[\\/]"),
#             ("folder_band2", r"[\\/]band-(left|right)[\\/]"),
#         ],
#     )
#     if band in {"left", "right"}:
#         return ("band", f"{band.title()} wrist only (16 ch)", None)

#     # ---- 4) amount of data (sessions) ----
#     # user=single_user_4sess etc
#     sess = _extract_from_path(
#         p,
#         [
#             ("user_sess", r"user=single_user_([0-9]+)sess"),
#             ("folder_sess", r"[\\/]sess=([0-9,]+,all)[\\/]"),  # not numeric; ignore for x
#         ],
#     )
#     if sess and sess.isdigit():
#         n = int(sess)
#         return ("sessions", f"{n} train session(s)", float(n))
#     # "all sessions" run often uses user=single_user (no suffix)
#     if re.search(r"user=single_user(?!_)", p) and re.search(r"[\\/]sess=", p):
#         return ("sessions", "All train sessions", 999.0)

#     # ---- 5) sampling rate ----
#     # model=subsample_transformer_ctc_1khz, transforms=sr_1khz, or folder 1khz/2khz/500hz
#     sr = _extract_from_path(
#         p,
#         [
#             ("model_sr", r"model=subsample_transformer_ctc_([0-9]+khz|[0-9]+hz)"),
#             ("transforms_sr", r"transforms=sr_([0-9]+khz|[0-9]+hz)"),
#             ("folder_sr_khz", r"[\\/]([0-9]+khz)[\\/]"),
#             ("folder_sr_hz", r"[\\/]([0-9]+hz)[\\/]"),
#         ],
#     )
#     if sr:
#         # normalize to Hz numeric x
#         if sr.endswith("khz"):
#             x = float(sr[:-3]) * 1000.0
#             label = sr.upper()
#         elif sr.endswith("hz"):
#             x = float(sr[:-2])
#             label = sr.upper()
#         else:
#             x = None
#             label = sr
#         return ("sampling", label, x)

#     return (None, None, None)


# # -------------------------
# # Plot helpers
# # -------------------------

# def save_bar_plot(records: List[RunRecord], title: str, out_path: Path):
#     labels = [r.label for r in records]
#     val = [r.val_cer for r in records]
#     test = [r.test_cer for r in records]

#     x = np.arange(len(labels))
#     width = 0.38

#     plt.figure(figsize=(10, 4.8))
#     plt.title(title)

#     b1 = plt.bar(x - width / 2, val, width, label="Val CER")
#     b2 = plt.bar(x + width / 2, test, width, label="Test CER")

#     plt.ylabel("CER (%)")
#     plt.xticks(x, labels, rotation=15, ha="right")
#     plt.grid(axis="y", alpha=0.3)
#     plt.legend()

#     for bars in (b1, b2):
#         for bar in bars:
#             h = bar.get_height()
#             plt.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.1f}", ha="center", va="bottom", fontsize=9)

#     plt.tight_layout()
#     out_path.parent.mkdir(parents=True, exist_ok=True)
#     plt.savefig(out_path, dpi=180)
#     plt.close()
#     print(f"Saved: {out_path}")


# def save_line_plot(records: List[RunRecord], title: str, xlabel: str, out_path: Path, x_is_hz: bool = False):
#     # sort by x
#     recs = sorted([r for r in records if r.x is not None], key=lambda r: r.x)
#     xs = np.array([r.x for r in recs], dtype=float)
#     val = np.array([r.val_cer for r in recs], dtype=float)
#     test = np.array([r.test_cer for r in recs], dtype=float)

#     plt.figure(figsize=(7.2, 4.8))
#     plt.title(title)
#     plt.plot(xs, val, marker="o", label="Val CER")
#     plt.plot(xs, test, marker="o", label="Test CER")
#     plt.xlabel(xlabel)
#     plt.ylabel("CER (%)")
#     plt.grid(alpha=0.3)
#     plt.legend()

#     # annotate points
#     for x, y in zip(xs, test):
#         plt.text(x, y + 0.2, f"{y:.1f}", ha="center", va="bottom", fontsize=9)

#     if x_is_hz:
#         # show nice ticks if common
#         plt.xticks(xs, [f"{int(v)}" for v in xs])

#     plt.tight_layout()
#     out_path.parent.mkdir(parents=True, exist_ok=True)
#     plt.savefig(out_path, dpi=180)
#     plt.close()
#     print(f"Saved: {out_path}")


# # -------------------------
# # Main
# # -------------------------

# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--root", type=str, required=True, help="Root directory containing Hydra logs/")
#     ap.add_argument("--outdir", type=str, default="graphs", help="Where to save figures/CSVs")
#     ap.add_argument("--pattern", type=str, default="*_log.out", help="Filename glob to match submitit .out logs")
#     args = ap.parse_args()

#     root = Path(args.root).expanduser().resolve()
#     outdir = Path(args.outdir).expanduser().resolve()
#     outdir.mkdir(parents=True, exist_ok=True)

#     log_files = list(root.rglob(args.pattern))
#     if not log_files:
#         raise SystemExit(f"No log files matched {args.pattern} under {root}")

#     all_runs: List[RunRecord] = []
#     for lf in log_files:
#         m = parse_final_val_test(lf)
#         if "val/CER" not in m or "test/CER" not in m:
#             continue  # skip incomplete logs

#         group, label, x = infer_ablation_group_and_label(lf)
#         if group is None:
#             continue

#         all_runs.append(
#             RunRecord(
#                 log_path=lf,
#                 label=label or lf.stem,
#                 group=group,
#                 x=x,
#                 val_cer=float(m.get("val/CER", np.nan)),
#                 test_cer=float(m.get("test/CER", np.nan)),
#                 val_loss=float(m.get("val/loss", np.nan)),
#                 test_loss=float(m.get("test/loss", np.nan)),
#             )
#         )

#     if not all_runs:
#         raise SystemExit("Found log files, but none contained val/test metrics with recognizable ablation labels.")

#     # Save a CSV summary of everything we parsed
#     csv_path = outdir / "ablation_summary.csv"
#     with open(csv_path, "w", newline="") as f:
#         w = csv.writer(f)
#         w.writerow(["group", "label", "x", "val_CER", "test_CER", "val_loss", "test_loss", "log_path"])
#         for r in sorted(all_runs, key=lambda rr: (rr.group, rr.x if rr.x is not None else 1e18, rr.label)):
#             w.writerow([r.group, r.label, r.x, r.val_cer, r.test_cer, r.val_loss, r.test_loss, str(r.log_path)])
#     print(f"Saved: {csv_path}")

#     # Bucket by group
#     buckets: Dict[str, List[RunRecord]] = {}
#     for r in all_runs:
#         buckets.setdefault(r.group, []).append(r)

#     # 1) augmentation bar plot
#     if "augmentation" in buckets:
#         # stable ordering
#         order = {"Full aug": 0, "No SpecAug": 1, "No jitter": 2, "No band rot": 3, "No aug": 4}
#         recs = sorted(buckets["augmentation"], key=lambda r: order.get(r.label, 999))
#         save_bar_plot(recs, "Ablation: data augmentation (Subsample Transformer)", outdir / "ablation_augmentation.png")

#     # 2) channels line plot
#     if "channels" in buckets:
#         recs = buckets["channels"]
#         save_line_plot(recs, "Ablation: number of channels vs CER", "Total channels used", outdir / "ablation_channels.png")

#     # 3) band left/right bar plot
#     if "band" in buckets:
#         order = {"Left wrist only (16 ch)": 0, "Right wrist only (16 ch)": 1}
#         recs = sorted(buckets["band"], key=lambda r: order.get(r.label, 999))
#         save_bar_plot(recs, "Ablation: one-wrist-only vs CER", outdir / "ablation_band_left_right.png")

#     # 4) sessions line plot
#     if "sessions" in buckets:
#         recs = buckets["sessions"]
#         # Move "All train sessions" to the end (x=999)
#         save_line_plot(recs, "Ablation: amount of training data vs CER", "# training sessions", outdir / "ablation_sessions.png")

#     # 5) sampling line plot
#     if "sampling" in buckets:
#         recs = buckets["sampling"]
#         save_line_plot(recs, "Ablation: sampling rate vs CER", "Sampling rate (Hz)", outdir / "ablation_sampling.png", x_is_hz=True)


# if __name__ == "__main__":
#     main()




#!/usr/bin/env python3
"""
Plot ablation study results from emg2qwerty Hydra/submitit logs.

- Accepts log files OR directories.
- If directory is provided, recursively searches for submitit_logs/**/**_log.out
- Extracts final val/test CER/loss from each log.
- For augmentation study, infers which augmentation was used by inspecting the printed Config.
- Produces a line plot (like your sampling graph), not histograms.
"""

import re
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# Parsing metrics from logs
# ----------------------------

def parse_final_val_test(log_path: Path) -> dict:
    """
    Parse val/CER, val/loss, test/CER, test/loss from log text.

    Supports:
    - Unicode table lines (box drawing)
    - Dict dump lines
    """
    result = {}
    table_pattern = re.compile(r"[\|\u2502]\s*(val|test)/(CER|loss)\s*[\|\u2502]?\s*([\d.]+)")
    dict_pattern = re.compile(r"['\"]?(val|test)/(CER|loss)['\"]?\s*:\s*([\d.]+)")

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = table_pattern.search(line)
            if m:
                key = f"{m.group(1)}/{m.group(2)}"
                result[key] = float(m.group(3))
                continue
            m = dict_pattern.search(line)
            if m:
                key = f"{m.group(1)}/{m.group(2)}"
                result[key] = float(m.group(3))
    return result


def read_text(log_path: Path) -> str:
    return log_path.read_text(encoding="utf-8", errors="replace")


# ----------------------------
# Augmentation inference
# ----------------------------

def infer_augmentation_variant(log_text: str) -> str:
    """
    Infer augmentation setup by presence of transforms in Hydra Config dump.
    This avoids needing multirun.yaml parsing and works even when runs are in different folders.

    Heuristics:
    - no_aug: none of {SpecAugment, TemporalAlignmentJitter, RandomBandRotation} present
    - no_specaug: missing SpecAugment
    - no_temporal_jitter: missing TemporalAlignmentJitter
    - no_band_rotation: missing RandomBandRotation
    - full_aug: all present
    """
    has_specaug = "emg2qwerty.transforms.SpecAugment" in log_text
    has_jitter = "emg2qwerty.transforms.TemporalAlignmentJitter" in log_text
    has_rotation = "emg2qwerty.transforms.RandomBandRotation" in log_text

    if (not has_specaug) and (not has_jitter) and (not has_rotation):
        return "no_aug"
    if not has_specaug:
        return "no_specaug"
    if not has_jitter:
        return "no_temporal_jitter"
    if not has_rotation:
        return "no_band_rotation"
    return "full_aug"


# ----------------------------
# Log discovery
# ----------------------------

def collect_log_files(inputs: list[Path]) -> list[Path]:
    """
    Accepts:
    - direct .out files
    - directories containing submitit_logs/**/**_log.out
    """
    logs: list[Path] = []
    for p in inputs:
        if p.is_file() and p.suffix == ".out":
            logs.append(p)
        elif p.is_dir():
            # typical structure: <exp>/submitit_logs/<jobid>/<jobid>_0_log.out
            logs.extend(sorted(p.glob("**/submitit_logs/**/**_log.out")))
        else:
            # allow passing submitit job folders directly too
            if p.is_file() and p.name.endswith("_log.out"):
                logs.append(p)

    # de-dup while preserving order
    seen = set()
    uniq = []
    for lp in logs:
        if lp not in seen:
            seen.add(lp)
            uniq.append(lp)
    return uniq


# ----------------------------
# Plotting
# ----------------------------

AUG_ORDER = ["no_aug", "no_band_rotation", "no_temporal_jitter", "no_specaug", "full_aug"]
AUG_PRETTY = {
    "no_aug": "No aug",
    "no_band_rotation": "No band rotation",
    "no_temporal_jitter": "No temporal jitter",
    "no_specaug": "No SpecAug",
    "full_aug": "Full aug",
}


def plot_augmentation(records: dict, out_path: Path | None, title: str | None):
    """
    records: dict[variant] = {"val/CER":..., "test/CER":..., ...}
    """
    # keep only variants we have
    variants = [v for v in AUG_ORDER if v in records]

    if not variants:
        raise SystemExit("No augmentation variants detected in provided logs.")

    x = np.arange(len(variants))
    val = [records[v]["val/CER"] for v in variants]
    test = [records[v]["test/CER"] for v in variants]

    labels = [AUG_PRETTY.get(v, v) for v in variants]

    plt.figure(figsize=(9, 5))
    plt.plot(x, val, marker="o", label="Val CER")
    plt.plot(x, test, marker="o", label="Test CER")
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylabel("CER (%)")
    plt.title(title or "Ablation: augmentation vs CER")
    plt.grid(alpha=0.3)
    plt.legend()

    # annotate points
    for xi, v in zip(x, val):
        if np.isfinite(v):
            plt.text(xi, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    for xi, v in zip(x, test):
        if np.isfinite(v):
            plt.text(xi, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        print(f"Saved: {out_path}")
    plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "paths",
        nargs="+",
        type=str,
        help="One or more .out log files OR experiment directories (will search submitit_logs/**/**_log.out).",
    )
    ap.add_argument("--mode", type=str, default="augmentation",
                    choices=["augmentation"],
                    help="Which ablation to plot (currently only augmentation here).")
    ap.add_argument("-o", "--output", type=str, default=None, help="Output figure path")
    ap.add_argument("--title", type=str, default=None, help="Figure title")
    args = ap.parse_args()

    inputs = [Path(p) for p in args.paths]
    log_files = collect_log_files(inputs)

    if not log_files:
        raise SystemExit("No *_log.out files found. Pass a directory that contains submitit_logs/ or pass .out files directly.")

    # Build augmentation records by selecting the *best/last* per variant.
    # Since each variant is one run, we just take the first log we find for that variant.
    records = {}
    for lf in log_files:
        txt = read_text(lf)
        variant = infer_augmentation_variant(txt)
        metrics = parse_final_val_test(lf)

        # require CER fields
        if "val/CER" not in metrics or "test/CER" not in metrics:
            continue

        # if multiple logs map to same variant (rare), keep the one with lowest val/CER
        if variant not in records or metrics["val/CER"] < records[variant]["val/CER"]:
            records[variant] = metrics | {"_log": str(lf)}

    print("Detected augmentation runs:")
    for k in AUG_ORDER:
        if k in records:
            m = records[k]
            print(f"  {k:17s} val/CER={m['val/CER']:.3f} test/CER={m['test/CER']:.3f}  ({m['_log']})")

    out_path = Path(args.output) if args.output else None
    plot_augmentation(records, out_path, args.title)


if __name__ == "__main__":
    main()