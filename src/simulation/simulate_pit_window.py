import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

DATA_PATH = os.path.join("data", "processed", "pit_strategy_model.csv")

def train_model(df):
    X = df[[
        "pit_lap",
        "pit_stop_number",
        "grid_position",
        "laps",
        "constructorId"
    ]]
    y = df["positions_gained"]

    categorical_features = ["constructorId"]
    numerical_features = ["pit_lap", "pit_stop_number", "grid_position", "laps"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first"), categorical_features),
            ("num", "passthrough", numerical_features)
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
    return pipeline

def simulate_for_scenario(model, grid_position, pit_stop_number, laps, constructorId):
    pit_laps = np.arange(1, laps + 1)

    sim_df = pd.DataFrame({
        "pit_lap": pit_laps,
        "pit_stop_number": pit_stop_number,
        "grid_position": grid_position,
        "laps": laps,
        "constructorId": constructorId
    })

    preds = model.predict(sim_df)
    sim_df["predicted_positions_gained"] = preds

    return sim_df

def main():
    print("Starting pit window simulation...")

    df = pd.read_csv(DATA_PATH)
    print("Loaded model dataset:", df.shape)

    # Train model
    model = train_model(df)
    print("Model trained.")

    # Scenario
    grid_position = 6
    pit_stop_number = 1
    laps = 57
    constructorId = "mclaren"

    # Baseline pit lap for this team
    team_avg_pit_lap = int(
        df[df["constructorId"] == constructorId]["pit_lap"].mean()
    )

    print(f"\nTeam average pit lap (baseline): {team_avg_pit_lap}")

    # Run simulation
    sim = simulate_for_scenario(
        model,
        grid_position=grid_position,
        pit_stop_number=pit_stop_number,
        laps=laps,
        constructorId=constructorId
    )

    # Baseline prediction
    baseline_row = sim[sim["pit_lap"] == team_avg_pit_lap].iloc[0]
    baseline_pred = baseline_row["predicted_positions_gained"]

    print(f"Baseline predicted positions gained at lap {team_avg_pit_lap}: {baseline_pred:.3f}")

    # Delta vs baseline
    sim["delta_vs_baseline"] = sim["predicted_positions_gained"] - baseline_pred

    # Best relative pit laps
    best = sim.sort_values("delta_vs_baseline", ascending=False).head(10)

    print("\nTop 10 Pit Laps Better Than Baseline:")
    print(best[[
        "pit_lap",
        "predicted_positions_gained",
        "delta_vs_baseline"
    ]])

    # Save results
    output_path = os.path.join("results", "metrics", "pit_window_simulation_relative.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sim.to_csv(output_path, index=False)

    print("\nRelative simulation saved to:")
    print(output_path)

if __name__ == "__main__":
    main()
