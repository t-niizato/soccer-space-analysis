from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))

from src.io import (
    load_tracking,
    tracking_to_long_df,
    load_players,
    add_player_info,
    ball_to_df,
)


def draw_pitch(ax, pitch_length=105, pitch_width=68):
    x_min, x_max = -pitch_length / 2, pitch_length / 2
    y_min, y_max = -pitch_width / 2, pitch_width / 2

    ax.plot(
        [x_min, x_max, x_max, x_min, x_min],
        [y_min, y_min, y_max, y_max, y_min],
        color="black",
        linewidth=1,
    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlim(x_min - 3, x_max + 3)
    ax.set_ylim(y_min - 3, y_max + 3)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def possession_to_df(tracking):
    rows = []

    for _, row in tracking.iterrows():
        p = row["possession"]

        if not isinstance(p, dict):
            continue

        rows.append(
            {
                "frame": row["frame"],
                "possession_player_id": p.get("player_id"),
                "possession_group": p.get("group"),
            }
        )

    return __import__("pandas").DataFrame(rows)


def main():
    match_id = 1886347

    start_frame = 1000
    end_frame = 1500
    step = 2

    print("Loading tracking...")

    tracking = load_tracking(match_id)
    tracking_long = tracking_to_long_df(tracking)
    players = load_players(match_id)
    tracking_long = add_player_info(tracking_long, players)

    ball = ball_to_df(tracking)
    possession = possession_to_df(tracking)

    print("Loaded.")

    frames = list(range(start_frame, end_frame + 1, step))

    fig, ax = plt.subplots(figsize=(10, 7))
    draw_pitch(ax)

    home_scatter = ax.scatter([], [], s=60, label="Home")
    away_scatter = ax.scatter([], [], s=60, label="Away")

    ball_scatter = ax.scatter([], [], s=140, marker="*", label="Ball")

    holder_scatter = ax.scatter(
        [],
        [],
        s=260,
        facecolors="none",
        edgecolors="black",
        linewidths=2.2,
        label="Possession",
    )

    title = ax.set_title("")
    ax.legend(loc="upper right")

    # 最大22人程度のラベルを先に作っておく
    label_texts = [
        ax.text(
            0,
            0,
            "",
            fontsize=7,
            ha="center",
            va="bottom",
        )
        for _ in range(30)
    ]

    def update(frame):
        frame_df = tracking_long[tracking_long["frame"] == frame].copy()

        home = frame_df[frame_df["team_side"] == "home"]
        away = frame_df[frame_df["team_side"] == "away"]

        home_scatter.set_offsets(home[["x", "y"]].to_numpy())
        away_scatter.set_offsets(away[["x", "y"]].to_numpy())

        ball_frame = ball[ball["frame"] == frame]

        if (
            len(ball_frame) > 0
            and ball_frame["ball_x"].notna().iloc[0]
            and ball_frame["ball_y"].notna().iloc[0]
        ):
            ball_scatter.set_offsets(
                ball_frame[["ball_x", "ball_y"]].to_numpy()
            )
        else:
            ball_scatter.set_offsets([[float("nan"), float("nan")]])

        possession_frame = possession[possession["frame"] == frame]

        if len(possession_frame) > 0:
            holder_id = possession_frame["possession_player_id"].iloc[0]
        else:
            holder_id = None

        holder = frame_df[frame_df["player_id"] == holder_id]

        if len(holder) > 0:
            holder_scatter.set_offsets(holder[["x", "y"]].to_numpy())
        else:
            holder_scatter.set_offsets([[float("nan"), float("nan")]])

        # ラベル更新
        for txt in label_texts:
            txt.set_text("")
            txt.set_position((0, 0))

        for txt, (_, r) in zip(label_texts, frame_df.iterrows()):
            name = r["display_id"]

            if name is None or str(name) == "nan":
                name = str(r["player_id"])

            txt.set_text(str(name))
            txt.set_position((r["x"], r["y"] + 1.2))

        title.set_text(f"Match {match_id}   Frame {frame}")

        return (
            home_scatter,
            away_scatter,
            ball_scatter,
            holder_scatter,
            title,
            *label_texts,
        )

    anim = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=40,
        blit=False,
    )

    out_dir = PROJECT_DIR / "figures"
    out_dir.mkdir(exist_ok=True)

    out_path = (
        out_dir
        / f"{match_id}_frames_{start_frame}_{end_frame}_labels_possession.mp4"
    )

    writer = FFMpegWriter(fps=25)
    anim.save(out_path, writer=writer, dpi=150)

    plt.close(fig)

    print("Saved:")
    print(out_path)


if __name__ == "__main__":
    main()