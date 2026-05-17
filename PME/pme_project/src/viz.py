import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sns.set(style='whitegrid')


def plot_hist(df: pd.DataFrame, col: str, bins=30, figsize=(8,5), save_path=None):
    plt.figure(figsize=figsize)
    sns.histplot(df[col].dropna(), bins=bins, kde=True)
    plt.title(f'Histogram of {col}')
    plt.xlabel(col)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


def plot_scatter_with_reg(df: pd.DataFrame, x: str, y: str, figsize=(8,6), save_path=None):
    plt.figure(figsize=figsize)
    sns.regplot(x=x, y=y, data=df, scatter_kws={'s':10}, line_kws={'color':'red'})
    plt.title(f'{y} vs {x} (with regression)')
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


def plot_box_by_group(df: pd.DataFrame, group_col: str, value_col: str, figsize=(8,6), save_path=None):
    plt.figure(figsize=figsize)
    sns.boxplot(x=group_col, y=value_col, data=df)
    plt.title(f'{value_col} by {group_col}')
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


def plot_corr_heatmap(df: pd.DataFrame, figsize=(10,8), save_path=None):
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=figsize)
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Correlation heatmap')
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


def plot_cluster_scatter(df: pd.DataFrame, x: str, y: str, cluster_col: str = 'Cluster', figsize=(8,6), save_path=None):
    plt.figure(figsize=figsize)
    sns.scatterplot(x=x, y=y, hue=cluster_col, palette='tab10', data=df, s=20)
    plt.title(f'Clusters: {cluster_col} on {x} vs {y}')
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()
