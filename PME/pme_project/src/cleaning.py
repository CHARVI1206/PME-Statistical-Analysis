import pandas as pd


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    # Trim column names
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Convert obvious numeric columns
    numeric_cols = ['ai_usage_time_minutes', 'last_exam_score', 'assignment_scores_avg', 'attendance_percentage', 'ai_generated_content_percentage']
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # Binary casting
    if 'uses_ai' in df.columns:
        df['uses_ai'] = df['uses_ai'].astype(int)

    # Drop exact duplicates
    df = df.drop_duplicates()

    return df


if __name__ == '__main__':
    import sys
    from data_loader import load_dataset
    df = load_dataset()
    df2 = basic_cleaning(df)
    print('After cleaning:', df2.shape)
    print(df2.info())
