import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

DATA_PATH = os.path.join("data", "processed", "pit_strategy_model.csv")

def train_team_model(df, team):
    df_team = df[df["constructorId"] == team]

    X = df_team[[
        "pit_lap",
        "pit_stop_number",
        "grid_position",
        "laps"
    ]]
    y = df_team["positions_gained"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", ["pit_lap", "pit_stop_number", "grid_position", "laps"])
        ]
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        random_state=42
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X, y)
    return pipeline, df_team

def simulate_for_team(model, df_team, grid_position, pit_stop_number, laps):
    pit_laps = np.arange(1, laps + 1)

    sim_df = pd.DataFrame({
        "pit_lap": pit_laps,
        "pit_stop_number": pit_stop_number,
        "grid_position": grid_position,
        "laps": laps
    })

    preds = model.predict(sim_df)
    sim_df["predicted_positions_gained"] = preds

    # Team baseline
    team_avg_pit_lap = int(df_team["pit_lap"].mean())
    baseline_pred = sim_df[sim_df["pit_lap"] == team_avg_pit_lap]["predicted_positions_gained"].iloc[0]

    sim_df["delta_vs_baseline"] = sim_df["predicted_positions_gained"] - baseline_pred

    return sim_df, team_avg_pit_lap, baseline_pred

def main():
    df = pd.read_csv(DATA_PATH)

    scenario = {
        "grid_position": 6,
        "pit_stop_number": 1,
        "laps": 57
    }

    for team in ["mclaren", "red-bull"]:
        print(f"\n==============================")
        print(f"TEAM: {team.upper()}")
        print("==============================")

        model, df_team = train_team_model(df, team)

        sim, avg_lap, baseline_pred = simulate_for_team(
            model,
            df_team,
            grid_position=scenario["grid_position"],
            pit_stop_number=scenario["pit_stop_number"],
            laps=scenario["laps"]
        )

        print(f"Team average pit lap (baseline): {avg_lap}")
        print(f"Baseline predicted positions gained: {baseline_pred:.3f}")

        best = sim.sort_values("delta_vs_baseline", ascending=False).head(10)

        print("\nTop 10 Pit Laps Better Than Baseline:")
        print(best[[
            "pit_lap",
            "predicted_positions_gained",
            "delta_vs_baseline"
        ]])

if __name__ == "__main__":
    main()
