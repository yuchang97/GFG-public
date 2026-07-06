"""Render the tau1 rows of fusion_metrics_full.csv into a wide method x metric table
(paper-style main table).

  Method              Metric    M.Scope M.Studio ... AVG
  NSG-VD              Recall    ...
                      Accuracy  ...
                      F1        ...
                      AUROC     ...
  GFG (Ours)          Recall    ...
  GFG + NSG-VD (α=0.5)...

Output CSV: fusion/results_test/fusion_table_tau1.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List

import pandas as pd


# generator column order
GEN_ORDER = [
    ("ModelScope", "M.Scope"),
    ("MorphStudio", "M.Studio"),
    ("MoonValley", "M.Valley"),
    ("HotShot", "HotShot"),
    ("Show_1", "Show1"),
    ("Gen2", "Gen2"),
    ("Crafter", "Crafter"),
    ("Lavie", "Lavie"),
    ("Sora", "Sora"),
    ("WildScrape", "Wild"),
]

VARIANT_LABEL = {
    "NSG": "NSG-VD",
    "GFG": "GFG (Ours)",
    "Equal": "GFG + NSG-VD (α=0.5)",
}

METRIC_KEYS = [("Recall", "Recall"), ("ACC", "Accuracy"), ("F1", "F1"), ("AUC", "AUROC")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="fusion/results_test/fusion_metrics_full.csv")
    parser.add_argument("--output", default="fusion/results_test/fusion_table_tau1.csv")
    parser.add_argument("--scale", type=float, default=100.0,
                        help="multiply values by scale (100 => percentages)")
    parser.add_argument("--decimals", type=int, default=2)
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        print(f"❌ Input not found: {src}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(src)

    # 输出表
    header = ["Method", "Metric"] + [disp for _, disp in GEN_ORDER] + ["AVG"]
    out_rows: List[List[str]] = [header]

    for variant, method_label in VARIANT_LABEL.items():
        for metric_key, metric_label in METRIC_KEYS:
            row = [method_label, metric_label]
            for gen_name, _ in GEN_ORDER:
                rec = df[(df["variant"] == variant) & (df["generator"] == gen_name)]
                if rec.empty:
                    row.append("")
                else:
                    val = float(rec[metric_key].iloc[0]) * args.scale
                    row.append(f"{val:.{args.decimals}f}")
            # AVG (read the csv's own AVG row rather than recomputing)
            avg_rec = df[(df["variant"] == variant) & (df["generator"] == "AVG")]
            if avg_rec.empty:
                row.append("")
            else:
                val = float(avg_rec[metric_key].iloc[0]) * args.scale
                row.append(f"{val:.{args.decimals}f}")
            out_rows.append(row)

    # 写 CSV
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerows(out_rows)
    print(f"💾 saved {out_path}")

    # 同时打印一下方便预览
    col_widths = [max(len(r[i]) for r in out_rows) for i in range(len(header))]
    for r in out_rows:
        print("  " + "  ".join(c.ljust(col_widths[i]) for i, c in enumerate(r)))


if __name__ == "__main__":
    main()
