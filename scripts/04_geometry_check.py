from pathlib import Path
import sys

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
)


def main():
    match_id = 1886347
    frame = 1000

    tracking = load_tracking(match_id)
    tracking_long = tracking_to_long_df(tracking)
    players = load_players(match_id)
    tracking_long = add_player_info(tracking_long, players)

    frame_df = extract_frame(tracking_long, frame)

    home_points = get_team_points(frame_df, "home")
    away_points = get_team_points(frame_df, "away")

    home_nn = nearest_neighbor_distances(home_points)
    away_nn = nearest_neighbor_distances(away_points)

    print("frame:", frame)
    print("all players:", len(frame_df))
    print("home players:", len(home_points))
    print("away players:", len(away_points))

    print("\nhome nearest neighbor distances:")
    print(home_nn)
    print("mean:", home_nn.mean())

    print("\naway nearest neighbor distances:")
    print(away_nn)
    print("mean:", away_nn.mean())


if __name__ == "__main__":
    main()