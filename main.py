import argparse
import importlib
import os

import pandas as pd

DATASETS = ("network", "phishing", "android")


def main():
    """Run the selected pipelines and save a combined comparison table."""
    parser = argparse.ArgumentParser(description="Run ThreatLens pipelines.")
    parser.add_argument("--dataset", choices=DATASETS + ("all",), default="all")
    choice = parser.parse_args().dataset
    names = DATASETS if choice == "all" else (choice,)

    tables = []
    for name in names:
        module = importlib.import_module(f"pipelines.{name}_pipeline")
        if not hasattr(module, "run"):
            print(f"Skipping {name}: pipeline not written")
            continue
        if not os.path.exists(module.CONFIG["csv_path"]):
            print(f"Skipping {name}: {module.CONFIG['csv_path']} not found")
            continue
        results = module.run()["results_df"].copy()
        results.insert(0, "dataset", name)
        tables.append(results)

    # only a full run may overwrite the combined table
    if len(tables) == len(DATASETS):
        os.makedirs("outputs/combined", exist_ok=True)
        pd.concat(tables).to_csv("outputs/combined/summary.csv", index=False)
        print("Saved outputs/combined/summary.csv")


if __name__ == "__main__":
    main()
