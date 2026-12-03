import os
import pandas as pd

BASE_PATH = os.path.join("data", "raw", "f1db-csv")
OUTPUT_PATH = os.path.join("data", "processed")

os.makedirs(OUTPUT_PATH, exist_ok=True)

def load(name):
    return pd.read_csv(os.path.join(BASE_PATH, name))

def main():
    # Load tables
    races = load("f1db-races.csv")
    results = load("f1db-races-race-results.csv")
    pit_stops = load("f1db-races-pit-stops.csv")
    constructors = load("f1db-constructors.csv")

    # 1. Filter to 2024 season
    races_2024 = races[races["year"] == 2024][["id", "round", "laps"]]
    races_2024 = races_2024.rename(columns={"id": "raceId"})

    # 2. Filter to McLaren and Red Bull
    target_teams = ["mclaren", "red-bull"]

    constructors_small = constructors[constructors["id"].isin(target_teams)][
        ["id", "name", "fullName"]
    ].rename(columns={"id": "constructorId"})

    # 3. Filter race results to 2024 + target teams
    results_2024 = results[
        (results["year"] == 2024) &
        (results["constructorId"].isin(target_teams))
    ][[
        "raceId",
        "round",
        "driverId",
        "constructorId",
        "gridPositionNumber",
        "positionNumber",
        "positionsGained",
        "pitStops"
    ]]

    results_2024 = results_2024.rename(columns={
        "gridPositionNumber": "grid_position",
        "positionNumber": "final_position",
        "positionsGained": "positions_gained"
    })

    # 4. Filter pit stops to 2024 + target teams
    pit_2024 = pit_stops[
        (pit_stops["year"] == 2024) &
        (pit_stops["constructorId"].isin(target_teams))
    ][[
        "raceId",
        "driverId",
        "constructorId",
        "stop",
        "lap",
        "timeMillis"
    ]]

    pit_2024 = pit_2024.rename(columns={
        "stop": "pit_stop_number",
        "lap": "pit_lap",
        "timeMillis": "pit_duration_ms"
    })

    # 5. Merge results with pit stops
    merged = pd.merge(
        pit_2024,
        results_2024,
        on=["raceId", "driverId", "constructorId"],
        how="inner"
    )

    # 6. Merge race metadata
    merged = pd.merge(
        merged,
        races_2024,
        on="raceId",
        how="left"
    )

    # 7. Save processed dataset
    output_file = os.path.join(OUTPUT_PATH, "pit_strategy_2024.csv")
    merged.to_csv(output_file, index=False)

    print("\nFinal dataset created:")
    print(output_file)
    print("Shape:", merged.shape)
    print("Columns:", list(merged.columns))
    print(merged.head(5))

if __name__ == "__main__":
    main()
