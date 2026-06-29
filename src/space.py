import pandas as pd

from src.geometry import voronoi_polygons, polygon_area


def compute_voronoi_space(frame_df: pd.DataFrame) -> pd.DataFrame:
    frame_df = frame_df.dropna(subset=["x", "y"]).copy()
    frame_df = frame_df.reset_index(drop=True)

    points = frame_df[["x", "y"]].to_numpy()

    polygons = voronoi_polygons(points)

    rows = []

    for i, polygon in enumerate(polygons):
        r = frame_df.iloc[i]

        area = polygon_area(polygon) if len(polygon) >= 3 else float("nan")

        rows.append({
            "frame": r["frame"],
            "player_id": r["player_id"],
            "display_id": r.get("display_id"),
            "team_side": r.get("team_side"),
            "x": r["x"],
            "y": r["y"],
            "voronoi_area": area,
            "polygon": polygon,
        })

    return pd.DataFrame(rows)