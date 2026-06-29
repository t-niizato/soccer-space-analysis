from pathlib import Path
import sys
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))

from src.io import (
    load_tracking,
    tracking_to_long_df,
    load_players,
    add_player_info,
)


def draw_pitch(ax, pitch_length=105, pitch_width=68):
    x_min, x_max = -pitch_length / 2, pitch_length / 2
    y_min, y_max = -pitch_width / 2, pitch_width / 2

    ax.plot([x_min, x_max, x_max, x_min, x_min],
            [y_min, y_min, y_max, y_max, y_min],
            color="black", linewidth=1)

    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_xlim(x_min - 3, x_max + 3)
    ax.set_ylim(y_min - 3, y_max + 3)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def main():
    match_id = 1886347
    frame = 1000

    tracking = load_tracking(match_id)
    tracking_long = tracking_to_long_df(tracking)
    players = load_players(match_id)
    tracking_long = add_player_info(tracking_long, players)

    frame_df = tracking_long[tracking_long["frame"] == frame].copy()

    print("frame:", frame)
    print("players:", len(frame_df))
    print(frame_df[["player_id", "team_side", "x", "y"]].head())

    fig, ax = plt.subplots(figsize=(10, 7))
    draw_pitch(ax)

    for team_side, group in frame_df.groupby("team_side"):
        ax.scatter(
            group["x"],
            group["y"],
            s=55,
            label=team_side,
            alpha=0.8,
        )

    ax.legend()
    ax.set_title(f"Match {match_id}, frame {frame}")

    out_dir = PROJECT_DIR / "figures"
    out_dir.mkdir(exist_ok=True)

    out_path = out_dir / f"{match_id}_frame_{frame}_teams.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.show()

    print("saved:", out_path)


if __name__ == "__main__":
    main()