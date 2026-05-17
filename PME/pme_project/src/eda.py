import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def quick_summary(df: pd.DataFrame):
    print('Shape:', df.shape)
    print(df.describe(include='all'))


def plot_corr_heatmap(df: pd.DataFrame, save_path=None):
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(10,8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Correlation heatmap')
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    from src.data_loader import load_dataset
    from src.cleaning import basic_cleaning
    df = load_dataset()
    df = basic_cleaning(df)
    quick_summary(df)
    # plot_corr_heatmap(df)
