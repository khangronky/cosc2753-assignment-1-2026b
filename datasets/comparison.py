from pathlib import Path
import pandas as pd


LEFT_FILE = "left.csv"
RIGHT_FILE = "right.csv"
SCRIPT_DIR = Path(__file__).resolve().parent


left = pd.read_csv(SCRIPT_DIR / LEFT_FILE)
right = pd.read_csv(SCRIPT_DIR / RIGHT_FILE)

comparison = left.merge(
    right,
    on="ID",
    suffixes=("left", "right"),
)

comparison["abs_difference"] = (
    comparison["TARGET_Capacity_left"] - comparison["TARGET_Capacity_right"]
).abs()

comparison = comparison.sort_values("abs_difference", ascending=False)
comparison.to_csv(SCRIPT_DIR / "comparison_results.csv", index=False)
