import pandas as pd
from pathlib import Path

# Default: look in project root; if not found, fall back to parent workspace folder
proj_root = Path(__file__).resolve().parents[1]
candidate = proj_root / 'ai_impact_student_performance_dataset.csv'
if candidate.exists():
    DATA_PATH = candidate
else:
    DATA_PATH = proj_root.parent / 'ai_impact_student_performance_dataset.csv'


def load_dataset(path: str | Path = None) -> pd.DataFrame:
    p = Path(path) if path else DATA_PATH
    df = pd.read_csv(p)
    return df


if __name__ == '__main__':
    df = load_dataset()
    print('Loaded:', df.shape)
    print(df.dtypes)
    print(df.head(3))
