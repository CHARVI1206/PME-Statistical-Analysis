import sys
from pathlib import Path

# Ensure project root is on sys.path when running scripts directly
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_dataset
from src.cleaning import basic_cleaning


def main():
    df = load_dataset()
    print('Original shape:', df.shape)
    dfc = basic_cleaning(df)
    print('Cleaned shape:', dfc.shape)
    print('\nColumn types:')
    print(dfc.dtypes)
    print('\nHead:')
    print(dfc.head(5).to_string(index=False))


if __name__ == '__main__':
    main()
