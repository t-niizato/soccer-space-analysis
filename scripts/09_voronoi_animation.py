from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Polygon as MplPolygon

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))

from src.io import (
    load_tracking,
    tracking_to_long_df,
    load_players,
    add_player_info,
    ball_to_df,
)

from src.geometry import extract_frame
from src.space import compute_voronoi_space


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

        rows.append({
            "frame": row["frame"],
            "possession_player_id": p.get("player_id"),
            "possession_group": p.get("group"),
        })

    return pd.DataFrame(rows)


def main():
    match_id = 1886347

    start_frame = 1000
    end_frame = 1500
    step = 2
    fps_out = 25

    print("Loading data...")

    tracking = load_tracking(match_id)
    tracking_long = tracking_to_long_df(tracking)
    players = load_players(match_id)
    tracking_long = add_player_info(tracking_long, players)

    ball = ball_to_df(tracking)
    possession = possession_to_df(tracking)

    frames = list(range(start_frame, end_frame + 1, step))

    print("Precomputing Voronoi spaces...")

    space_by_frame = {}

    for frame in frames:
        frame_df = extract_frame(tracking_long, frame)
        space_by_frame[frame] = compute_voronoi_space(frame_df)

    print("Making animation...")

    fig, ax = plt.subplots(figsize=(10, 7))
    draw_pitch(ax)

    home_scatter = ax.scatter([], [], s=55, label="home", zorder=5)
    away_scatter = ax.scatter([], [], s=55, label="away", zorder=5)
    ball_scatter = ax.scatter([], [], s=120, marker="*", label="ball", zorder=7)

    delta_player_scatter = ax.scatter(
        [],
        [],
        s=280,
        facecolors="none",
        edgecolors="black",
        linewidths=2.5,
        label="max |ΔArea| player",
        zorder=8,
    )

    title = ax.set_title("")
    info_text = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        family="monospace",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
        zorder=10,
    )

    ax.legend(loc="upper right")

    voronoi_patches = []
    delta_patch = None

    label_texts = [
        ax.text(
            0,
            0,
            "",
            fontsize=7,
            ha="center",
            va="bottom",
            zorder=9,
        )
        for _ in range(30)
    ]

    def clear_voronoi():
        nonlocal voronoi_patches, delta_patch

        for patch in voronoi_patches:
            patch.remove()

        voronoi_patches = []

        if delta_patch is not None:
            delta_patch.remove()
            delta_patch = None

    def get_gain_loss_rows(frame):
        frame_index = frames.index(frame)

        if frame_index == 0:
            return None, None

        prev_frame = frames[frame_index - 1]

        current = space_by_frame[frame].copy()
        previous = space_by_frame[prev_frame][
            ["player_id", "voronoi_area"]
        ].copy()

        merged = current.merge(
            previous,
            on="player_id",
            how="left",
            suffixes=("", "_prev"),
        )

        merged["d_area"] = (
            merged["voronoi_area"]
            - merged["voronoi_area_prev"]
        )

        merged = merged[np.isfinite(merged["d_area"])].copy()

        if merged.empty:
            return None, None

        gain_row = merged.loc[merged["d_area"].idxmax()]
        loss_row = merged.loc[merged["d_area"].idxmin()]

        return gain_row, loss_row


def main():
    match_id = 1886347

    start_frame = 1000
    end_frame = 1500
    step = 2
    fps_out = 25

    print("Loading data...")

    tracking = load_tracking(match_id)
    tracking_long = tracking_to_long_df(tracking)
    players = load_players(match_id)
    tracking_long = add_player_info(tracking_long, players)

    ball = ball_to_df(tracking)
    possession = possession_to_df(tracking)

    frames = list(range(start_frame, end_frame + 1, step))

    print("Precomputing Voronoi spaces...")

    space_by_frame = {}

    for frame in frames:
        frame_df = extract_frame(tracking_long, frame)
        space_by_frame[frame] = compute_voronoi_space(frame_df)

    print("Making animation...")

    fig, ax = plt.subplots(figsize=(10, 7))
    draw_pitch(ax)

    home_scatter = ax.scatter([], [], s=55, label="home", zorder=5)
    away_scatter = ax.scatter([], [], s=55, label="away", zorder=5)
    ball_scatter = ax.scatter([], [], s=120, marker="*", label="ball", zorder=7)

    gain_player_scatter = ax.scatter(
        [],
        [],
        s=280,
        facecolors="none",
        edgecolors="darkorange",
        linewidths=2.5,
        label="max gain player",
        zorder=8,
    )

    loss_player_scatter = ax.scatter(
        [],
        [],
        s=280,
        facecolors="none",
        edgecolors="deepskyblue",
        linewidths=2.5,
        label="max loss player",
        zorder=8,
    )

    title = ax.set_title("")

    info_text = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        family="monospace",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
        zorder=10,
    )

    ax.legend(loc="upper right")

    voronoi_patches = []
    gain_patch = None
    loss_patch = None

    label_texts = [
        ax.text(
            0,
            0,
            "",
            fontsize=7,
            ha="center",
            va="bottom",
            zorder=9,
        )
        for _ in range(30)
    ]

    def clear_voronoi():
        nonlocal voronoi_patches, gain_patch, loss_patch

        for patch in voronoi_patches:
            patch.remove()

        voronoi_patches = []

        if gain_patch is not None:
            gain_patch.remove()
            gain_patch = None

        if loss_patch is not None:
            loss_patch.remove()
            loss_patch = None

    def get_gain_loss_rows(frame):
        frame_index = frames.index(frame)

        if frame_index == 0:
            return None, None

        prev_frame = frames[frame_index - 1]

        current = space_by_frame[frame].copy()
        previous = space_by_frame[prev_frame][
            ["player_id", "voronoi_area"]
        ].copy()

        merged = current.merge(
            previous,
            on="player_id",
            how="left",
            suffixes=("", "_prev"),
        )

        merged["d_area"] = (
            merged["voronoi_area"]
            - merged["voronoi_area_prev"]
        )

        merged = merged[np.isfinite(merged["d_area"])].copy()

        if merged.empty:
            return None, None

        gain_row = merged.loc[merged["d_area"].idxmax()]
        loss_row = merged.loc[merged["d_area"].idxmin()]

        return gain_row, loss_row

    def add_cell_patch(row, facecolor, edgecolor):
        poly = row["polygon"]

        if poly is None or len(poly) < 3:
            return None

        patch = MplPolygon(
            poly,
            closed=True,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.8,
            alpha=0.35,
            zorder=3,
        )

        ax.add_patch(patch)
        return patch

    def update(frame):
        nonlocal gain_patch, loss_patch

        clear_voronoi()

        space_df = space_by_frame[frame]

        home = space_df[space_df["team_side"] == "home"]
        away = space_df[space_df["team_side"] == "away"]

        home_scatter.set_offsets(home[["x", "y"]].to_numpy())
        away_scatter.set_offsets(away[["x", "y"]].to_numpy())

        for _, r in space_df.iterrows():
            poly = r["polygon"]

            if poly is None or len(poly) < 3:
                continue

            patch = MplPolygon(
                poly,
                closed=True,
                fill=False,
                edgecolor="gray",
                linewidth=0.6,
                alpha=0.65,
                zorder=2,
            )

            ax.add_patch(patch)
            voronoi_patches.append(patch)

        gain_row, loss_row = get_gain_loss_rows(frame)

        if gain_row is not None:
            gain_patch = add_cell_patch(
                gain_row,
                facecolor="orange",
                edgecolor="darkorange",
            )

            gain_player_scatter.set_offsets(
                np.array([[gain_row["x"], gain_row["y"]]])
            )
        else:
            gain_player_scatter.set_offsets([[np.nan, np.nan]])

        if loss_row is not None:
            loss_patch = add_cell_patch(
                loss_row,
                facecolor="cyan",
                edgecolor="deepskyblue",
            )

            loss_player_scatter.set_offsets(
                np.array([[loss_row["x"], loss_row["y"]]])
            )
        else:
            loss_player_scatter.set_offsets([[np.nan, np.nan]])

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
            ball_scatter.set_offsets([[np.nan, np.nan]])

        poss_frame = possession[possession["frame"] == frame]

        if len(poss_frame) > 0:
            poss_player = poss_frame["possession_player_id"].iloc[0]
            poss_group = poss_frame["possession_group"].iloc[0]
        else:
            poss_player = None
            poss_group = None

        if poss_player is not None:
            holder = space_df[space_df["player_id"] == poss_player]

            if len(holder) > 0:
                holder_team = holder["team_side"].iloc[0]
                holder_label = holder["display_id"].iloc[0]
            else:
                holder_team = None
                holder_label = None
        else:
            holder_team = None
            holder_label = None

        for txt in label_texts:
            txt.set_text("")
            txt.set_position((0, 0))

        for txt, (_, r) in zip(label_texts, space_df.iterrows()):
            txt.set_text(str(r["display_id"]))
            txt.set_position((r["x"], r["y"] + 1.1))

        time_sec = frame / 25.0

        title.set_text(
            f"Voronoi gain/loss dynamics | match {match_id} | frame {frame}"
        )

        if gain_row is None:
            gain_info = "gain       : None\n"
        else:
            gain_info = (
                f"gain       : {gain_row['d_area']:+.1f} m^2 "
                f"{gain_row['display_id']} ({gain_row['team_side']})\n"
            )

        if loss_row is None:
            loss_info = "loss       : None\n"
        else:
            loss_info = (
                f"loss       : {loss_row['d_area']:+.1f} m^2 "
                f"{loss_row['display_id']} ({loss_row['team_side']})\n"
            )

        info_text.set_text(
            f"time       : {time_sec:.2f} s\n"
            f"frame      : {frame}\n"
            f"{gain_info}"
            f"{loss_info}"
            f"possession : {holder_label} ({holder_team})\n"
            f"poss group : {poss_group}\n"
            f"orange     : max area gain\n"
            f"cyan       : max area loss"
        )

        return (
            home_scatter,
            away_scatter,
            ball_scatter,
            gain_player_scatter,
            loss_player_scatter,
            title,
            info_text,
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
        / f"{match_id}_voronoi_gain_loss_animation_{start_frame}_{end_frame}.mp4"
    )

    writer = FFMpegWriter(fps=fps_out)
    anim.save(out_path, writer=writer, dpi=150)

    plt.close(fig)

    print("saved:")
    print(out_path)


if __name__ == "__main__":
    main()