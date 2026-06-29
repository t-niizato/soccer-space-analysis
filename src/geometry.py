import numpy as np
import pandas as pd
from scipy.spatial import distance_matrix, Delaunay, Voronoi

def extract_frame(
    tracking_long: pd.DataFrame,
    frame: int,
    only_detected: bool = False,
) -> pd.DataFrame:
    frame_df = tracking_long[tracking_long["frame"] == frame].copy()

    frame_df = frame_df.dropna(subset=["x", "y"])

    if only_detected:
        frame_df = frame_df[frame_df["is_detected"] == True].copy()

    return frame_df


def get_team_points(
    frame_df: pd.DataFrame,
    team_side: str,
) -> np.ndarray:
    team_df = frame_df[frame_df["team_side"] == team_side].copy()
    return team_df[["x", "y"]].to_numpy()


def nearest_neighbor_distances(points: np.ndarray) -> np.ndarray:
    if len(points) < 2:
        return np.array([])

    D = distance_matrix(points, points)

    np.fill_diagonal(D, np.inf)

    return D.min(axis=1)


def triangle_areas(points: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    areas = []

    for tri in simplices:
        p1, p2, p3 = points[tri]

        area = 0.5 * abs(
            np.cross(p2 - p1, p3 - p1)
        )

        areas.append(area)

    return np.array(areas)


def delaunay_triangle_areas(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return np.array([])

    tri = Delaunay(points)

    return triangle_areas(points, tri.simplices)


def voronoi_finite_polygons_2d(vor: Voronoi, radius: float = 200):
    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input")

    new_regions = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)

    all_ridges = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region_idx in enumerate(vor.point_region):
        vertices = vor.regions[region_idx]

        if all(v >= 0 for v in vertices):
            new_regions.append(vertices)
            continue

        ridges = all_ridges[p1]
        new_region = [v for v in vertices if v >= 0]

        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1

            if v1 >= 0:
                continue

            tangent = vor.points[p2] - vor.points[p1]
            tangent = tangent / np.linalg.norm(tangent)

            normal = np.array([-tangent[1], tangent[0]])

            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, normal)) * normal

            far_point = vor.vertices[v2] + direction * radius

            new_vertices.append(far_point.tolist())
            new_region.append(len(new_vertices) - 1)

        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)

        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_region = np.asarray(new_region)[np.argsort(angles)]

        new_regions.append(new_region.tolist())

    return new_regions, np.asarray(new_vertices)

def voronoi_cell_areas(
    points: np.ndarray,
    radius: float = 200,
    pitch_length: float = 105,
    pitch_width: float = 68,
    clip_to_pitch: bool = True,
) -> np.ndarray:
    polygons = voronoi_polygons(
        points,
        radius=radius,
        pitch_length=pitch_length,
        pitch_width=pitch_width,
        clip_to_pitch=clip_to_pitch,
    )

    areas = []

    for polygon in polygons:
        if len(polygon) < 3:
            areas.append(float("nan"))
        else:
            areas.append(polygon_area(polygon))

    return np.asarray(areas)


def polygon_area(coords: np.ndarray) -> float:
    if len(coords) < 3:
        return float("nan")

    x = coords[:, 0]
    y = coords[:, 1]

    return 0.5 * abs(
        np.dot(x, np.roll(y, -1))
        - np.dot(y, np.roll(x, -1))
    )

def clip_polygon_to_rect(
    polygon: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> np.ndarray:
    def clip_edge(poly, inside, intersect):
        if len(poly) == 0:
            return poly

        output = []
        prev = poly[-1]
        prev_inside = inside(prev)

        for curr in poly:
            curr_inside = inside(curr)

            if curr_inside:
                if not prev_inside:
                    output.append(intersect(prev, curr))
                output.append(curr)
            elif prev_inside:
                output.append(intersect(prev, curr))

            prev = curr
            prev_inside = curr_inside

        return np.array(output)

    poly = polygon.copy()

    poly = clip_edge(
        poly,
        lambda p: p[0] >= x_min,
        lambda p1, p2: p1 + (p2 - p1) * ((x_min - p1[0]) / (p2[0] - p1[0])),
    )

    poly = clip_edge(
        poly,
        lambda p: p[0] <= x_max,
        lambda p1, p2: p1 + (p2 - p1) * ((x_max - p1[0]) / (p2[0] - p1[0])),
    )

    poly = clip_edge(
        poly,
        lambda p: p[1] >= y_min,
        lambda p1, p2: p1 + (p2 - p1) * ((y_min - p1[1]) / (p2[1] - p1[1])),
    )

    poly = clip_edge(
        poly,
        lambda p: p[1] <= y_max,
        lambda p1, p2: p1 + (p2 - p1) * ((y_max - p1[1]) / (p2[1] - p1[1])),
    )

    return poly

def voronoi_polygons(
    points: np.ndarray,
    radius: float = 200,
    pitch_length: float = 105,
    pitch_width: float = 68,
    clip_to_pitch: bool = True,
) -> list[np.ndarray]:
    if len(points) < 4:
        return []

    vor = Voronoi(points)
    regions, vertices = voronoi_finite_polygons_2d(vor, radius=radius)

    x_min, x_max = -pitch_length / 2, pitch_length / 2
    y_min, y_max = -pitch_width / 2, pitch_width / 2

    polygons = []

    for region in regions:
        polygon = vertices[region]

        if clip_to_pitch:
            polygon = clip_polygon_to_rect(
                polygon,
                x_min=x_min,
                x_max=x_max,
                y_min=y_min,
                y_max=y_max,
            )

        polygons.append(polygon)

    return polygons