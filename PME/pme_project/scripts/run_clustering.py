import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_dataset
from src.cleaning import basic_cleaning
from src.clustering import run_kmeans
from src.viz import plot_cluster_scatter


def main():
    df = basic_cleaning(load_dataset())
    features = ['ai_usage_time_minutes', 'last_exam_score', 'study_hours_per_day']
    dfc, km = run_kmeans(df, features, n_clusters=3)
    print('Cluster distribution:')
    print(dfc['Cluster'].value_counts())

    plot_cluster_scatter(dfc, 'ai_usage_time_minutes', 'last_exam_score', cluster_col='Cluster')

if __name__ == '__main__':
    main()
