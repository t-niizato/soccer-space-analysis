from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))

from src.io import (
    load_match,
    load_tracking,
    load_dynamic_events,
    load_phases,
    tracking_to_long_df,
)

def main():
    match_id = 1886347

    match = load_match(match_id)
    tracking = load_tracking(match_id)
    tracking_long = tracking_to_long_df(tracking)

    print("\ntracking_long:")
    print(tracking_long.shape)
    print(tracking_long.head())
    print(tracking_long["player_id"].nunique())
    events = load_dynamic_events(match_id)
    phases = load_phases(match_id)

    print("match keys:")
    print(match.keys())

    print("\ntracking:")
    print(tracking.shape)
    print(tracking.head())

    print("\nevents:")
    print(events.shape)
    print(events.head())

    print("\nphases:")
    print(phases.shape)
    print(phases.head())

    cache_dir = PROJECT_DIR / "cache"
    cache_dir.mkdir(exist_ok=True)

    tracking.to_pickle(cache_dir / f"{match_id}_tracking.pkl")
    tracking_long.to_pickle(cache_dir / f"{match_id}_tracking_long.pkl")
    events.to_pickle(cache_dir / f"{match_id}_dynamic_events.pkl")
    phases.to_pickle(cache_dir / f"{match_id}_phases.pkl")

    print("\nsaved cache files.")



if __name__ == "__main__":
    main()