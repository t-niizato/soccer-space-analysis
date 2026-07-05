from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))

from src.powerlaw import empirical_ccdf


def exclude_goalkeepers_heuristic(space_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, team_df in space_df.groupby("team_side"):
        team_df = team_df.copy()

        median_x = team_df["x"].median()

        if median_x < 0:
            gk_idx = team_df["x"].idxmin()
        else:
            gk_idx = team_df["x"].idxmax()

        team_df = team_df.drop(index=gk_idx)
        rows.append(team_df)

    if len(rows) == 0:
        return pd.DataFrame()

    return pd.concat(rows, ignore_index=True)


def run_lengths(values):
    runs = []

    if len(values) == 0:
        return runs

    current = values[0]
    length = 1

    for v in values[1:]:
        if v == current:
            length += 1
        else:
            runs.append((current, length))
            current = v
            length = 1

    runs.append((current, length))
    return runs


def main():
    match_id = 1886347

    start_frame = 10
    end_frame = 59060
    step = 10
    fps = 25

    EPS = 1.0  # 1 m²以内なら前フレームのlargest ownerを維持

    in_csv = (
        PROJECT_DIR
        / "cache"
        / f"{match_id}_space_dynamics_detail_{start_frame}_{end_frame}.csv"
    )

    df = pd.read_csv(in_csv)

    largest_rows = []
    previous_owner = None

    for frame, frame_df in df.groupby("frame"):
        frame_df = frame_df.dropna(
            subset=["voronoi_area", "x", "y"]
        ).copy()

        if frame_df.empty:
            continue

        frame_df = exclude_goalkeepers_heuristic(frame_df)

        if frame_df.empty:
            continue

        max_area = frame_df["voronoi_area"].max()

        candidates = frame_df[
            frame_df["voronoi_area"] >= max_area - EPS
        ].copy()

        if previous_owner is not None:
            prev = candidates[
                candidates["player_id"] == previous_owner
            ]

            if len(prev) > 0:
                largest = prev.iloc[0]
            else:
                largest = candidates.loc[
                    candidates["voronoi_area"].idxmax()
                ]
        else:
            largest = candidates.loc[
                candidates["voronoi_area"].idxmax()
            ]

        previous_owner = largest["player_id"]

        largest_rows.append({
            "frame": frame,
            "time_sec": frame / fps,
            "player_id": largest["player_id"],
            "display_id": largest["display_id"],
            "team_side": largest["team_side"],
            "voronoi_area": largest["voronoi_area"],
            "x": largest["x"],
            "y": largest["y"],
        })

    largest_df = pd.DataFrame(largest_rows)
    largest_df = largest_df.sort_values("frame").reset_index(drop=True)

    runs = run_lengths(largest_df["player_id"].to_list())

    lifetime_rows = []
    start_idx = 0

    for player_id, n_frames in runs:
        segment = largest_df.iloc[start_idx:start_idx + n_frames]

        lifetime_rows.append({
            "player_id": player_id,
            "display_id": segment["display_id"].iloc[0],
            "team_side": segment["team_side"].iloc[0],
            "start_frame": segment["frame"].iloc[0],
            "end_frame": segment["frame"].iloc[-1],
            "start_time_sec": segment["time_sec"].iloc[0],
            "end_time_sec": segment["time_sec"].iloc[-1],
            "n_steps": n_frames,
            "duration_sec": n_frames * step / fps,
            "mean_area": segment["voronoi_area"].mean(),
            "max_area": segment["voronoi_area"].max(),
        })

        start_idx += n_frames

    lifetime_df = pd.DataFrame(lifetime_rows)

    cache_dir = PROJECT_DIR / "cache"
    cache_dir.mkdir(exist_ok=True)

    out_largest = (
        cache_dir
        / f"{match_id}_largest_space_owner_{start_frame}_{end_frame}_step{step}.csv"
    )

    out_lifetime = (
        cache_dir
        / f"{match_id}_largest_space_lifetime_{start_frame}_{end_frame}_step{step}.csv"
    )

    out_owner_summary = (
        cache_dir
        / f"{match_id}_largest_space_owner_summary_{start_frame}_{end_frame}_step{step}.csv"
    )

    largest_df.to_csv(out_largest, index=False)
    lifetime_df.to_csv(out_lifetime, index=False)

    owner_summary = (
        lifetime_df
        .groupby(["display_id", "team_side"])
        .agg(
            n_events=("duration_sec", "count"),
            total_time=("duration_sec", "sum"),
            mean_time=("duration_sec", "mean"),
            max_time=("duration_sec", "max"),
        )
        .sort_values("total_time", ascending=False)
    )

    owner_summary.to_csv(out_owner_summary)

    print("largest owners:")
    print(largest_df.head())

    print("\nlifetimes:")
    print(lifetime_df.head())

    print("\nlifetime summary:")
    print(lifetime_df["duration_sec"].describe())

    print("\nowner summary:")
    print(owner_summary.head())

    print("\nsaved:")
    print(out_largest)
    print(out_lifetime)
    print(out_owner_summary)

    fig_dir = PROJECT_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(
        largest_df["time_sec"],
        largest_df["voronoi_area"],
        linewidth=0.8,
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Largest Voronoi area excluding GK (m²)")
    ax.set_title("Largest field-player space over time")

    out_ts = (
        fig_dir
        / f"{match_id}_largest_space_timeseries_{start_frame}_{end_frame}_step{step}.png"
    )

    fig.savefig(out_ts, dpi=200, bbox_inches="tight")
    plt.close(fig)

    x = lifetime_df["duration_sec"].to_numpy()
    x = x[np.isfinite(x) & (x > 0)]

    x_emp, y_emp = empirical_ccdf(x)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(x_emp, y_emp, "o", markersize=3)
    ax.set_xlabel("Largest-space lifetime (s)")
    ax.set_ylabel("P(X ≥ x)")
    ax.set_title("CCDF of largest-space owner lifetime")

    out_ccdf = (
        fig_dir
        / f"{match_id}_largest_space_lifetime_ccdf_{start_frame}_{end_frame}_step{step}.png"
    )

    fig.savefig(out_ccdf, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(out_ts)
    print(out_ccdf)


if __name__ == "__main__":
    main()