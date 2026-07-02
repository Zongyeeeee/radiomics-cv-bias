#!/usr/bin/env python3
"""Grid-size ablation statistics (§5.6).

Paired large-vs-small grid comparison of the optimistic bias for the four
non-XGBoost model families, on the datasets where both grids completed. This
reproduces the numbers reported in §5.6 of the manuscript.

Run: python3 experiments/grid_ablation_stats.py
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = os.path.join(os.path.dirname(HERE), "results", "_cells")


def main():
    df = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(CELLS, "*.parquet"))],
                   ignore_index=True)
    small = (df[df.grid_size == "small"][["dataset", "model", "bias"]]
             .rename(columns={"bias": "b_small"}))
    large = (df[(df.grid_size == "large") & (df.calibration == True)]  # noqa: E712
             [["dataset", "model", "bias"]].rename(columns={"bias": "b_large"}))
    m = small.merge(large, on=["dataset", "model"]).dropna()
    print(f"Grid-size ablation: {len(m)} paired cells, {m.dataset.nunique()} datasets")
    print(f"{'model':8} {'n':>3} {'small':>7} {'large':>7} {'meanRed':>8} {'%red':>5} {'Wilcoxon p':>11}")
    for mdl in ["logreg", "linsvm", "rbfsvm", "rf"]:
        sub = m[m.model == mdl]
        red = sub.b_large - sub.b_small
        w = wilcoxon(sub.b_large, sub.b_small, alternative="greater")
        print(f"{mdl:8} {len(sub):>3} {sub.b_small.mean():>7.4f} {sub.b_large.mean():>7.4f} "
              f"{red.mean():>+8.4f} {100*red.mean()/sub.b_large.mean():>4.0f}% {w.pvalue:>11.1e}")
    allred = m.b_large - m.b_small
    wall = wilcoxon(m.b_large, m.b_small, alternative="greater")
    print(f"OVERALL  {len(m):>3} {' ':>7} {' ':>7} {allred.mean():>+8.4f} "
          f"{' ':>5} {wall.pvalue:>11.1e}  | small<large on {100*(allred>0).mean():.0f}% of cells")


if __name__ == "__main__":
    main()
