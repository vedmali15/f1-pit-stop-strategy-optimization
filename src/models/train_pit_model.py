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

def main():
    df = pd.read_csv(DATA_PATH)

    # Define features and target
    X = df[[
        "pit_lap",
        "pit_stop_number",
        "grid_position",
        "laps",
        "constructorId"
    ]]
    y = df["positions_gained"]

    # Categorical and numerical columns
    categorical_features = ["constructorId"]
    numerical_features = ["pit_lap", "pit_stop_number", "grid_position", "laps"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first"), categorical_features),
            ("num", "passthrough", numerical_features)
        ]
    )

    # Baseline model
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        random_state=42
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # Train
    pipeline.fit(X_train, y_train)

    # Predict
    y_pred = pipeline.predict(X_test)

    # Evaluate
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\nModel Performance:")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    # Feature importance (from random forest)
    model_fitted = pipeline.named_steps["model"]
    feature_names = (
        list(pipeline.named_steps["preprocessor"]
             .named_transformers_["cat"]
             .get_feature_names_out(categorical_features))
        + numerical_features
    )

    importances = model_fitted.feature_importances_
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    print("\nFeature Importances:")
    print(importance_df)

if __name__ == "__main__":
    main()
