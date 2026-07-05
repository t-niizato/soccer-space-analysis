from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))

from src.powerlaw import (
    empirical_ccdf,
    choose_discrete_xmin_by_ks,
    bootstrap_gof_discrete_powerlaw,
    compare_discrete_powerlaw_exponential,
)


def main():
    match_id = 1886347

    start_frame = 10
    end_frame = 59060
    step = 10
    fps = 25

    n_tail_min = 200
    n_boot = 1000
    seed = 0

    in_csv = (
        PROJECT_DIR
        / "cache"
        / f"{match_id}_largest_space_lifetime_{start_frame}_{end_frame}_step{step}.csv"
    )

    df = pd.read_csv(in_csv)

    x_steps = df["n_steps"].to_numpy()
    x_steps = x_steps[np.isfinite(x_steps) & (x_steps > 0)].astype(int)
    x_sec = x_steps * step / fps

    print("n samples:", len(x_steps))
    print("steps min/median/max:", np.min(x_steps), np.median(x_steps), np.max(x_steps))
    print("sec   min/median/max:", np.min(x_sec), np.median(x_sec), np.max(x_sec))
    print("step percentiles:", np.percentile(x_steps, [25, 50, 75, 90, 95, 99]))

    # ===== 1. discrete power-law fit =====
    best, result_df = choose_discrete_xmin_by_ks(
        x_steps,
        n_tail_min=n_tail_min,
    )

    xmin = int(best["xmin"])
    alpha = float(best["alpha"])
    xmin_sec = xmin * step / fps

    print("\nBest discrete power-law fit by KS")
    print("---------------------------------")
    print(best)

    # ===== 2. Clauset bootstrap GOF =====
    gof = bootstrap_gof_discrete_powerlaw(
        x_steps,
        xmin=xmin,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
        n_tail_min=n_tail_min,
    )

    print("\nClauset bootstrap GOF")
    print("---------------------")
    print(f"KS observed = {gof['ks_obs']:.4f}")
    print(f"p value     = {gof['p']:.4f}")
    print(f"n_boot      = {gof['n_boot']}")
    print(f"n_tail      = {gof['n_tail']}")

    # ===== 3. power law vs exponential =====
    cmp = compare_discrete_powerlaw_exponential(
        x_steps,
        xmin=xmin,
        alpha=alpha,
    )

    print("\nDiscrete power law vs exponential")
    print("---------------------------------")
    for k, v in cmp.items():
        print(f"{k}: {v}")

    fig_dir = PROJECT_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)

    cache_dir = PROJECT_DIR / "cache"
    cache_dir.mkdir(exist_ok=True)

    # ===== save result tables =====
    out_csv = (
        cache_dir
        / f"{match_id}_largest_space_lifetime_discrete_powerlaw_results_"
        f"{start_frame}_{end_frame}_step{step}.csv"
    )
    result_df.to_csv(out_csv, index=False)

    out_cmp = (
        cache_dir
        / f"{match_id}_largest_space_lifetime_model_comparison_"
        f"{start_frame}_{end_frame}_step{step}.csv"
    )
    pd.DataFrame([cmp]).to_csv(out_cmp, index=False)

    out_gof = (
        cache_dir
        / f"{match_id}_largest_space_lifetime_bootstrap_gof_"
        f"{start_frame}_{end_frame}_step{step}.csv"
    )
    pd.DataFrame(
        {
            "ks_boot": gof["ks_boot"],
        }
    ).to_csv(out_gof, index=False)

    # ===== CCDF plot =====
    x_emp, y_emp = empirical_ccdf(x_steps)

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.step(
        x_emp,
        y_emp,
        where="post",
        linewidth=1.2,
        label="empirical lifetime",
    )

    ax.plot(
        x_emp,
        y_emp,
        "o",
        markersize=4,
    )

    grid = np.arange(xmin, np.max(x_steps) + 1)

    weights = grid.astype(float) ** (-alpha)
    survival = np.array([
        weights[grid >= k].sum() / weights.sum()
        for k in grid
    ])

    idx0 = np.searchsorted(x_emp, xmin, side="left")
    S0 = y_emp[idx0] if idx0 < len(y_emp) else y_emp[-1]

    ax.step(
        grid,
        S0 * survival,
        where="post",
        linewidth=2,
        label="discrete power-law fit",
    )

    ax.axvline(
        xmin,
        color="black",
        linestyle=":",
        linewidth=1,
        label=f"xmin={xmin} steps",
    )

    info = (
        f"discrete PL\n"
        f"alpha = {alpha:.3f}\n"
        f"xmin = {xmin} steps\n"
        f"xmin = {xmin_sec:.2f} s\n"
        f"KS = {best['ks_D']:.3f}\n"
        f"GOF p = {gof['p']:.3f}\n"
        f"n_tail = {int(best['n_used'])}\n"
        f"dAIC exp-PL = {cmp['delta_AIC_exp_minus_powerlaw']:.1f}\n"
        f"LR PL-exp = {cmp['LR_powerlaw_minus_exp']:.1f}"
    )

    ax.text(
        0.05,
        0.05,
        info,
        transform=ax.transAxes,
        fontsize=8,
        family="monospace",
        va="bottom",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Largest-space owner lifetime (steps)")
    ax.set_ylabel("P(X >= x)")
    ax.set_title("Discrete CCDF of largest-space owner lifetime")
    ax.legend()

    out_fit = (
        fig_dir
        / f"{match_id}_largest_space_lifetime_discrete_powerlaw_fit_"
        f"{start_frame}_{end_frame}_step{step}.png"
    )

    fig.savefig(out_fit, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ===== histogram/count plot =====
    counts = (
        pd.Series(x_steps)
        .value_counts()
        .sort_index()
        .reset_index()
    )
    counts.columns = ["n_steps", "count"]
    counts["duration_sec"] = counts["n_steps"] * step / fps

    out_counts = (
        cache_dir
        / f"{match_id}_largest_space_lifetime_step_counts_"
        f"{start_frame}_{end_frame}_step{step}.csv"
    )
    counts.to_csv(out_counts, index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(counts["n_steps"], counts["count"], width=0.8)
    ax.set_xlabel("Lifetime (steps)")
    ax.set_ylabel("Count")
    ax.set_title("Discrete lifetime counts")

    out_hist = (
        fig_dir
        / f"{match_id}_largest_space_lifetime_step_counts_"
        f"{start_frame}_{end_frame}_step{step}.png"
    )

    fig.savefig(out_hist, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ===== text summary =====
    out_txt = (
        fig_dir
        / f"{match_id}_largest_space_lifetime_discrete_powerlaw_"
        f"{start_frame}_{end_frame}_step{step}.txt"
    )

    out_txt.write_text(
        "Best discrete power-law fit by KS\n"
        "---------------------------------\n"
        f"{best.to_string()}\n\n"
        "Clauset bootstrap GOF\n"
        "---------------------\n"
        f"KS observed = {gof['ks_obs']:.6f}\n"
        f"p value     = {gof['p']:.6f}\n"
        f"n_boot      = {gof['n_boot']}\n"
        f"n_tail      = {gof['n_tail']}\n\n"
        "Discrete power law vs exponential\n"
        "---------------------------------\n"
        + "\n".join([f"{k}: {v}" for k, v in cmp.items()])
        + "\n\n"
        f"n_tail_min = {n_tail_min}\n"
        f"step = {step}\n"
        f"fps = {fps}\n",
        encoding="utf-8",
    )

    print("\nsaved:")
    print(out_csv)
    print(out_cmp)
    print(out_gof)
    print(out_fit)
    print(out_counts)
    print(out_hist)
    print(out_txt)


if __name__ == "__main__":
    main()