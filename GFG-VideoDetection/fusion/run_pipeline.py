"""Single entry point for the whole fusion pipeline (paper Case 3, Step 4).

It runs, in order:
  1. scoring the NSG-VD velocity stream   (scoring.run_scoring)
  2. scoring the GFG kinetic stream        (scoring.run_scoring)
  3. score-level fusion + evaluation       (evaluation.run_evaluation)

The heavy lifting lives in `scoring.py` and `evaluation.py`; this file only wires them
together from one combined config.

Config (yaml) has three sections:
  nsg:      <scoring config for the NSG-VD stream>       (see scoring.py)
  kinetic:  <scoring config for the GFG kinetic stream>  (see scoring.py)
  fusion:   <fusion/eval config>                         (see evaluation.py)

Usage (from the repo root GFG-VideoDetection/):
  python fusion/run_pipeline.py --config fusion/configs/pipeline.yaml

Flags to run only part of it:
  --skip-scoring   reuse existing npz scores, only run fusion/eval
  --only-scoring   only produce the npz scores, skip fusion/eval
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from scoring import run_scoring
from evaluation import run_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NSG-VD + GFG scoring and fusion in one shot.")
    parser.add_argument("--config", required=True, help="combined pipeline config")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-scoring", action="store_true",
                        help="reuse existing npz scores; only run fusion/eval")
    parser.add_argument("--only-scoring", action="store_true",
                        help="only produce npz scores; skip fusion/eval")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for key in ("nsg", "kinetic", "fusion"):
        if key not in cfg:
            raise KeyError(f"Config missing required section: '{key}'")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not args.skip_scoring:
        print("\n########## [1/3] Scoring NSG-VD velocity stream ##########")
        run_scoring(cfg["nsg"], num_workers=args.num_workers,
                    batch_size=args.batch_size, device=device)

        print("\n########## [2/3] Scoring GFG kinetic stream ##########")
        run_scoring(cfg["kinetic"], num_workers=args.num_workers,
                    batch_size=args.batch_size, device=device)
    else:
        print("\n########## Skipping scoring (reusing existing npz) ##########")

    if args.only_scoring:
        print("\n✅ Scoring complete (fusion skipped by --only-scoring).")
        return 0

    print("\n########## [3/3] Score-level fusion + evaluation ##########")
    run_evaluation(cfg["fusion"])

    print("\n✅ Pipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
