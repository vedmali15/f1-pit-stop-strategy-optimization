import os
import pandas as pd

DATA_PATH = os.path.join("data", "processed", "pit_strategy_2024.csv")

def main():
    df = pd.read_csv(DATA_PATH)

    print("\nBasic Info:")
    print(df.info())

    print("\nConstructor counts:")
    print(df["constructorId"].value_counts())

    print("\nPit stop number distribution:")
    print(df["pit_stop_number"].value_counts().sort_index())

    print("\nPit lap summary:")
    print(df["pit_lap"].describe())

    print("\nAverage pit lap by team:")
    print(df.groupby("constructorId")["pit_lap"].mean())

    print("\nAverage positions gained by pit lap (binned):")
    df["pit_lap_bin"] = pd.cut(df["pit_lap"], bins=[0, 10, 20, 30, 40, 60])
    print(df.groupby("pit_lap_bin")["positions_gained"].mean())

if __name__ == "__main__":
    main()
