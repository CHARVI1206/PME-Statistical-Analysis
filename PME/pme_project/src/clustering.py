from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import pandas as pd


def run_kmeans(df: pd.DataFrame, features: list, n_clusters=3, random_state=42):
    df = df.copy()
    scaler = StandardScaler()
    X = df[features].astype(float).fillna(0)
    Xs = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = kmeans.fit_predict(Xs)
    df['Cluster'] = labels
    return df, kmeans


if __name__ == '__main__':
    from src.data_loader import load_dataset
    from src.cleaning import basic_cleaning
    df = basic_cleaning(load_dataset())
    features = ['ai_usage_time_minutes', 'last_exam_score', 'study_hours_per_day']
    dfc, model = run_kmeans(df, features)
    print('Cluster counts:')
    print(dfc['Cluster'].value_counts())
