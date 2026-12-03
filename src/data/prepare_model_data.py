import os
import pandas as pd

INPUT_PATH = os.path.join("data", "processed", "pit_strategy_2024.csv")
OUTPUT_PATH = os.path.join("data", "processed", "pit_strategy_model.csv")

def main():
    df = pd.read_csv(INPUT_PATH)

    # Keep only relevant columns
    df = df[[
        "raceId",
        "round_x",
        "driverId",
        "constructorId",
        "pit_stop_number",
        "pit_lap",
        "pit_duration_ms",
        "grid_position",
        "final_position",
        "positions_gained",
        "laps"
    ]]

    df = df.rename(columns={"round_x": "round"})

    # Drop rows with missing target or key features
    df = df.dropna(subset=[
        "grid_position",
        "final_position",
        "positions_gained"
    ])

    # Save clean modeling data
    df.to_csv(OUTPUT_PATH, index=False)

    print("Model dataset created:")
    print(OUTPUT_PATH)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print(df.head(5))

if __name__ == "__main__":
    main()
