from pathlib import Path
import json
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
OPENDATA_DIR = PROJECT_DIR.parent / "opendata"
DATA_DIR = OPENDATA_DIR / "data"


def get_match_dir(match_id: int | str) -> Path:
    return DATA_DIR / "matches" / str(match_id)


def load_match(match_id: int | str) -> dict:
    path = get_match_dir(match_id) / f"{match_id}_match.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_tracking(match_id: int | str) -> pd.DataFrame:
    path = get_match_dir(match_id) / f"{match_id}_tracking_extrapolated.jsonl"
    return pd.read_json(path, lines=True)


def load_dynamic_events(match_id: int | str) -> pd.DataFrame:
    path = get_match_dir(match_id) / f"{match_id}_dynamic_events.csv"
    return pd.read_csv(path)


def load_phases(match_id: int | str) -> pd.DataFrame:
    path = get_match_dir(match_id) / f"{match_id}_phases_of_play.csv"
    return pd.read_csv(path)

def tracking_to_long_df(tracking: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, row in tracking.iterrows():
        frame = row["frame"]
        timestamp = row["timestamp"]
        period = row["period"]

        for p in row["player_data"]:
            rows.append({
                "frame": frame,
                "timestamp": timestamp,
                "period": period,
                "player_id": p.get("player_id"),
                "x": p.get("x"),
                "y": p.get("y"),
                "is_detected": p.get("is_detected"),
            })

    return pd.DataFrame(rows)

def load_players(match_id: int | str) -> pd.DataFrame:
    match = load_match(match_id)
    players = match["players"]

    rows = []
    for p in players:
        rows.append({
            "player_id": p.get("id"),
            "first_name": p.get("first_name"),
            "last_name": p.get("last_name"),
            "short_name": p.get("short_name"),
            "team_id": p.get("team_id"),
            "team_name": p.get("team_name"),
            "jersey_number": p.get("jersey_number"),
            "position": p.get("position"),
            "is_goalkeeper": p.get("position") == "Goalkeeper",
        })

    return pd.DataFrame(rows)

def load_players(match_id: int | str) -> pd.DataFrame:
    match = load_match(match_id)

    home_team = match["home_team"]
    away_team = match["away_team"]

    team_map = {
        home_team["id"]: {
            "team_name": home_team.get("name"),
            "team_side": "home",
        },
        away_team["id"]: {
            "team_name": away_team.get("name"),
            "team_side": "away",
        },
    }

    rows = []
    for p in match["players"]:
        team_id = p.get("team_id")
        team_info = team_map.get(team_id, {})

        rows.append({
            "player_id": p.get("id"),
            "first_name": p.get("first_name"),
            "last_name": p.get("last_name"),
            "short_name": p.get("short_name"),
            "team_id": team_id,
            "team_name": team_info.get("team_name"),
            "team_side": team_info.get("team_side"),
            "jersey_number": p.get("jersey_number"),
            "position": p.get("position"),
            "is_goalkeeper": p.get("position") == "Goalkeeper",
        })

    players_df = pd.DataFrame(rows)

    # チームごとに player_id 順で固定番号を付与
    players_df = players_df.sort_values(
        ["team_side", "player_id"]
    ).copy()

    players_df["team_player_index"] = (
        players_df
        .groupby("team_side")
        .cumcount()
        + 1
    )

    players_df["display_id"] = (
        players_df["team_side"].str[0].str.upper()
        + players_df["team_player_index"].astype(str).str.zfill(2)
    )

    return players_df


def add_player_info(tracking_long: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "player_id",
        "display_id",
        "short_name",
        "team_id",
        "team_name",
        "team_side",
        "jersey_number",
        "position",
        "is_goalkeeper",
    ]

    return tracking_long.merge(
        players[cols],
        on="player_id",
        how="left",
    )

def ball_to_df(tracking: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, row in tracking.iterrows():
        b = row["ball_data"]

        if not isinstance(b, dict):
            continue

        rows.append({
            "frame": row["frame"],
            "timestamp": row["timestamp"],
            "period": row["period"],
            "ball_x": b.get("x"),
            "ball_y": b.get("y"),
            "ball_z": b.get("z"),
            "ball_is_detected": b.get("is_detected"),
        })

    return pd.DataFrame(rows)