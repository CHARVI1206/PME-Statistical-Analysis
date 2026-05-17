import pandas as pd
from scipy.stats import ttest_ind, chi2_contingency, pearsonr


def create_groups(df: pd.DataFrame, ai_col='ai_usage_time_minutes', performance_col='last_exam_score', ai_threshold=120, perf_threshold=75):
    df = df.copy()
    if ai_col in df.columns:
        df['AI_Group'] = df[ai_col].apply(lambda x: 'High' if pd.notna(x) and x > ai_threshold else 'Low')
    if performance_col in df.columns:
        df['Performance'] = df[performance_col].apply(lambda x: 'High' if pd.notna(x) and x >= perf_threshold else 'Low')
    return df


def t_test_between_groups(df: pd.DataFrame, group_col: str, value_col: str):
    groups = df.groupby(group_col)[value_col]
    try:
        gnames = list(groups.groups.keys())
        if len(gnames) != 2:
            raise ValueError('t-test requires exactly two groups')
        a = groups.get_group(gnames[0]).dropna()
        b = groups.get_group(gnames[1]).dropna()
        tstat, p = ttest_ind(a, b, equal_var=False)
        return {'group_names': gnames, 'tstat': float(tstat), 'pvalue': float(p), 'n1': len(a), 'n2': len(b)}
    except Exception as e:
        return {'error': str(e)}


def chi_square_test(df: pd.DataFrame, col1: str, col2: str):
    try:
        contingency = pd.crosstab(df[col1], df[col2])
        chi2, p, dof, expected = chi2_contingency(contingency)
        return {'chi2': float(chi2), 'pvalue': float(p), 'dof': int(dof), 'expected': expected.tolist()}
    except Exception as e:
        return {'error': str(e)}


def pearson_correlation(df: pd.DataFrame, col_x: str, col_y: str):
    try:
        x = df[col_x].astype(float)
        y = df[col_y].astype(float)
        mask = x.notna() & y.notna()
        corr, p = pearsonr(x[mask], y[mask])
        return {'corr': float(corr), 'pvalue': float(p), 'n': int(mask.sum())}
    except Exception as e:
        return {'error': str(e)}


if __name__ == '__main__':
    from src.data_loader import load_dataset
    from src.cleaning import basic_cleaning
    df = basic_cleaning(load_dataset())
    df = create_groups(df)
    print('T-test AI_Group vs last_exam_score:')
    print(t_test_between_groups(df, 'AI_Group', 'last_exam_score'))
    print('\nChi-square AI_Group vs Performance:')
    print(chi_square_test(df, 'AI_Group', 'Performance'))
    print('\nPearson ai_usage_time_minutes vs last_exam_score:')
    print(pearson_correlation(df, 'ai_usage_time_minutes', 'last_exam_score'))
