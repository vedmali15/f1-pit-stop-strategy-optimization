import os
import pandas as pd

# Base path to raw data
BASE_PATH = os.path.join("data", "raw", "f1db-csv")

def load_csv(name):
    path = os.path.join(BASE_PATH, name)
    print(f"\nLoading: {path}")
    df = pd.read_csv(path)
    print(f"Shape: {df.shape}")
    print("Columns:", list(df.columns))
    print(df.head(3))
    return df

def main():
    races = load_csv("f1db-races.csv")
    results = load_csv("f1db-races-race-results.csv")
    pit_stops = load_csv("f1db-races-pit-stops.csv")
    constructors = load_csv("f1db-constructors.csv")
    drivers = load_csv("f1db-drivers.csv")
    fastest_laps = load_csv("f1db-races-fastest-laps.csv")

if __name__ == "__main__":
    main()
