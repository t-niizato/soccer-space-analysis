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

from src.geometry import (
    extract_frame,
    get_team_points,
    nearest_neighbor_distances,
    voronoi_cell_areas,
)

def main():
    match_id = 1886347

    start_frame = 1000
    end_frame = 3000
    step = 5

    print("Loading data...")

    tracking = load_tracking(match_id)
    tracking_long = tracking_to_long_df(tracking)
    players = load_players(match_id)
    tracking_long = add_player_info(tracking_long, players)

    print("Computing time series...")

    rows = []

    for frame in range(start_frame, end_frame + 1, step):
        frame_df = extract_frame(tracking_long, frame)

        home_points = get_team_points(frame_df, "home")
        away_points = get_team_points(frame_df, "away")

        home_nn = nearest_neighbor_distances(home_points)
        away_nn = nearest_neighbor_distances(away_points)

        all_points = frame_df[["x", "y"]].to_numpy()
        all_voronoi = voronoi_cell_areas(all_points)
        home_voronoi = voronoi_cell_areas(home_points)
        away_voronoi = voronoi_cell_areas(away_points)

        rows.append({
            "frame": frame,
            "time_sec": frame / 25.0,
            "n_home": len(home_points),
            "n_away": len(away_points),
            "home_nn_mean": home_nn.mean() if len(home_nn) > 0 else float("nan"),
            "away_nn_mean": away_nn.mean() if len(away_nn) > 0 else float("nan"),
            "home_nn_median": pd.Series(home_nn).median() if len(home_nn) > 0 else float("nan"),
            "away_nn_median": pd.Series(away_nn).median() if len(away_nn) > 0 else float("nan"),
            "all_voronoi_mean": all_voronoi.mean() if len(all_voronoi) > 0 else float("nan"),
            "all_voronoi_var": all_voronoi.var() if len(all_voronoi) > 0 else float("nan"),
            "all_voronoi_max": all_voronoi.max() if len(all_voronoi) > 0 else float("nan"),

            "home_voronoi_mean": home_voronoi.mean() if len(home_voronoi) > 0 else float("nan"),
            "away_voronoi_mean": away_voronoi.mean() if len(away_voronoi) > 0 else float("nan"),
        })

    df = pd.DataFrame(rows)

    cache_dir = PROJECT_DIR / "cache"
    cache_dir.mkdir(exist_ok=True)

    out_csv = cache_dir / f"{match_id}_nn_timeseries_{start_frame}_{end_frame}.csv"
    df.to_csv(out_csv, index=False)

    print(df.head())
    print("saved csv:", out_csv)

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(df["time_sec"], df["home_nn_mean"], label="home mean NN")
    ax.plot(df["time_sec"], df["away_nn_mean"], label="away mean NN")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean nearest-neighbor distance (m)")
    ax.set_title(f"Nearest-neighbor distance time series: match {match_id}")
    ax.legend()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["time_sec"], df["all_voronoi_max"], label="max Voronoi area")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Max Voronoi cell area")
    ax.legend()

    out_dir = PROJECT_DIR / "figures"
    out_dir.mkdir(exist_ok=True)

    out_png = out_dir / f"{match_id}_nn_timeseries_{start_frame}_{end_frame}.png"
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.show()

    print("saved figure:", out_png)


if __name__ == "__main__":
    main()