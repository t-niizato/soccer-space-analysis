from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))

from src.io import (
    load_tracking,
    tracking_to_long_df,
    load_players,
    add_player_info,
)

from src.geometry import extract_frame
from src.space import compute_voronoi_space


def main():
    match_id = 1886347

    # start_frame = 1000
    # end_frame = 3000
    # step = 5
    start_frame = 10
    end_frame = 59060
    step = 10
    fps = 25

    print("Loading data...")

    tracking = load_tracking(match_id)
    tracking_long = tracking_to_long_df(tracking)
    players = load_players(match_id)
    tracking_long = add_player_info(tracking_long, players)

    print("Computing Voronoi space dynamics...")

    all_rows = []

    for frame in range(start_frame, end_frame + 1, step):
        frame_df = extract_frame(tracking_long, frame)
        space_df = compute_voronoi_space(frame_df)

        space_df["time_sec"] = frame / fps
        all_rows.append(space_df)

    df = pd.concat(all_rows, ignore_index=True)

    df = df.sort_values(["player_id", "frame"]).copy()

    dt = step / fps

    df["d_area"] = (
        df.groupby("player_id")["voronoi_area"]
        .diff()
    )

    df["d_area_dt"] = df["d_area"] / dt

    df["abs_d_area"] = df["d_area"].abs()
    df["abs_d_area_dt"] = df["d_area_dt"].abs()

    # frameごとの集計
    summary = (
        df.groupby("frame")
        .agg(
            time_sec=("time_sec", "first"),
            max_area=("voronoi_area", "max"),
            var_area=("voronoi_area", "var"),
            mean_abs_d_area=("abs_d_area", "mean"),
            max_abs_d_area=("abs_d_area", "max"),
            mean_abs_d_area_dt=("abs_d_area_dt", "mean"),
            max_abs_d_area_dt=("abs_d_area_dt", "max"),
        )
        .reset_index()
    )

    cache_dir = PROJECT_DIR / "cache"
    cache_dir.mkdir(exist_ok=True)

    out_detail = cache_dir / f"{match_id}_space_dynamics_detail_{start_frame}_{end_frame}.csv"
    out_summary = cache_dir / f"{match_id}_space_dynamics_summary_{start_frame}_{end_frame}.csv"

    df.to_csv(out_detail, index=False)
    summary.to_csv(out_summary, index=False)

    print("saved detail:", out_detail)
    print("saved summary:", out_summary)

    print(summary.head())

    # 図1: 最大Voronoi面積
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(summary["time_sec"], summary["max_area"], label="max Voronoi area")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Area (m²)")
    ax.set_title("Maximum Voronoi cell area")
    ax.legend()

    fig_dir = PROJECT_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)

    out_fig1 = fig_dir / f"{match_id}_max_voronoi_area_{start_frame}_{end_frame}.png"
    fig.savefig(out_fig1, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 図2: 空間変化量
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(
        summary["time_sec"],
        summary["mean_abs_d_area"],
        label="mean |ΔArea|",
    )
    ax.plot(
        summary["time_sec"],
        summary["max_abs_d_area"],
        label="max |ΔArea|",
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("|ΔArea| (m²)")
    ax.set_title("Voronoi space generation / disappearance")
    ax.legend()

    out_fig2 = fig_dir / f"{match_id}_space_darea_{start_frame}_{end_frame}.png"
    fig.savefig(out_fig2, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("saved figures:")
    print(out_fig1)
    print(out_fig2)


if __name__ == "__main__":
    main()