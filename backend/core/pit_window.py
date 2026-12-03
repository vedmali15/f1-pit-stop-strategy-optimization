import pandas as pd
import os

BASE_PATH = os.path.dirname(
    os.path.dirname(os.path.dirname(__file__))
)

SIMULATION_PATH = os.path.join(
    BASE_PATH, "results", "metrics", "pit_window_simulation_relative.csv"
)

def load_simulation_data():
    return pd.read_csv(SIMULATION_PATH)

def get_team_pit_window(team: str):
    df = load_simulation_data()
    team_df = df[df["constructorId"] == team].copy()
    team_df = team_df.dropna(
        subset=["pit_lap", "predicted_positions_gained", "delta_vs_baseline"]
    )

    if team_df.empty:
        return None

    baseline_lap = int(team_df["pit_lap"].median())

    best_row = team_df.loc[
        team_df["delta_vs_baseline"].idxmax()
    ]

    return {
        "team": team,
        "baseline_pit_lap": baseline_lap,
        "optimal_pit_lap": int(best_row["pit_lap"]),
        "expected_position_gain": round(
            float(best_row["delta_vs_baseline"]), 2
        ),
        "strategy_curve": team_df[
            ["pit_lap", "predicted_positions_gained"]
        ].sort_values("pit_lap").to_dict(orient="records")
    }
