from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "IBM-HR-Analytics-Employee-Attrition-and-Performance-Revised.csv"


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the dataset from the default path or from a user provided CSV path."""
    csv_path = Path(path) if path is not None else DATA_PATH
    return pd.read_csv(csv_path)


if __name__ == '__main__':
    df = load_data()
    print(len(df))