from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))

from src.powerlaw import (
    compare_powerlaw_family,
    summarize_comparison,
    empirical_ccdf,
    ccdf_truncated_powerlaw,
)


def get_value(res, key):
    if isinstance(res, dict):
        return res.get(key, np.nan)
    return getattr(res, key, np.nan)


def main():
    match_id = 1886347
    # start_frame = 1000
    # end_frame = 3000
    start_frame = 10
    end_frame = 59060
    step = 10
    MIN_AREA_CHANGE = 1.0


    in_csv = (
        PROJECT_DIR
        / "cache"
        / f"{match_id}_space_dynamics_detail_{start_frame}_{end_frame}.csv"
    )

    df = pd.read_csv(in_csv)

    x = df["abs_d_area"].to_numpy()
    x = x[np.isfinite(x) & (x > 0)]
    x = x[x >= MIN_AREA_CHANGE]
    print(np.percentile(x, [1, 5, 10, 20, 50]))
    
    print("n samples:", len(x))
    print("min/median/max:", np.min(x), np.median(x), np.max(x))

    # まず各モデルごとに xmin 推定
    preliminary = compare_powerlaw_family(
        x,
        models=("shifted_exp", "truncated", "powerlaw"),
        n_tail_min=400,
        n_boot=0,
    )

    powerlaw_xmin = get_value(preliminary["powerlaw"], "xmin")

    # 同じ xmin で比較
    results = compare_powerlaw_family(
        x,
        models=("shifted_exp", "truncated", "powerlaw"),
        fixed_xmin=powerlaw_xmin,
        n_boot=0,
    )

    summary = summarize_comparison(results)
    print(summary)

    trunc = results["truncated"]

    xmin = get_value(trunc, "xmin")
    alpha = get_value(trunc, "alpha")
    xc = get_value(trunc, "xc")
    ks = get_value(trunc, "ks_D")
    aic = get_value(trunc, "aic")

    x_emp, y_emp = empirical_ccdf(x)

    out_dir = PROJECT_DIR / "figures"
    out_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.loglog(
        x_emp,
        y_emp,
        "o",
        markersize=3,
        label="empirical |ΔArea|",
    )

    grid = np.logspace(
        np.log10(xmin),
        np.log10(np.max(x)),
        300,
    )

    y_fit = ccdf_truncated_powerlaw(
        grid,
        xmin=xmin,
        alpha=alpha,
        xc=xc,
    )

    idx0 = np.searchsorted(x_emp, xmin, side="left")
    if idx0 < len(y_emp):
        S0 = y_emp[idx0]
    else:
        S0 = y_emp[-1]

    ax.loglog(
        grid,
        S0 * y_fit,
        "-",
        linewidth=2,
        label="truncated power-law fit",
    )

    ax.axvline(
        xmin,
        linestyle=":",
        linewidth=1,
        color="black",
        label=f"xmin={xmin:.2f}",
    )

    text = (
        f"truncated PL\n"
        f"alpha = {alpha:.3f}\n"
        f"xc = {xc:.3f}\n"
        f"KS = {ks:.3f}\n"
        f"AIC = {aic:.1f}"
    )

    ax.text(
        0.05,
        0.05,
        text,
        transform=ax.transAxes,
        fontsize=8,
        family="monospace",
        va="bottom",
    )

    ax.set_xlabel("|ΔArea| (m²)")
    ax.set_ylabel("P(X ≥ x)")
    ax.set_title("CCDF of Voronoi space-change bursts")
    ax.legend()

    out_png = out_dir / f"{match_id}_abs_darea_truncated_fit_{start_frame}_{end_frame}.png"
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)

    out_txt = out_dir / f"{match_id}_abs_darea_powerlaw_{start_frame}_{end_frame}.txt"
    out_txt.write_text(summary, encoding="utf-8")

    print("saved:")
    print(out_png)
    print(out_txt)


if __name__ == "__main__":
    main()