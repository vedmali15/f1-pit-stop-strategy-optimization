import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

DATA_PATH = os.path.join("data", "processed", "pit_strategy_model.csv")

def train_for_team(df, team):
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

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    importances = pipeline.named_steps["model"].feature_importances_

    feature_names = ["pit_lap", "pit_stop_number", "grid_position", "laps"]

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    return rmse, r2, importance_df

def main():
    df = pd.read_csv(DATA_PATH)

    for team in ["mclaren", "red-bull"]:
        print(f"\n===== Team: {team.upper()} =====")

        rmse, r2, importance_df = train_for_team(df, team)

        print(f"RMSE: {rmse:.4f}")
        print(f"R2 Score: {r2:.4f}")

        print("\nFeature Importances:")
        print(importance_df)

if __name__ == "__main__":
    main()
