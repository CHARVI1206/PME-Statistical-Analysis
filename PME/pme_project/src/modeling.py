import statsmodels.api as sm
import pandas as pd


def simple_ols(df: pd.DataFrame, target: str = 'last_exam_score', predictors: list | None = None):
    if predictors is None:
        predictors = ['ai_usage_time_minutes']
    X = df[predictors].copy()
    X = sm.add_constant(X)
    y = df[target]
    model = sm.OLS(y, X, missing='drop').fit()
    return model


if __name__ == '__main__':
    from src.data_loader import load_dataset
    from src.cleaning import basic_cleaning
    df = basic_cleaning(load_dataset())
    m = simple_ols(df, predictors=['ai_usage_time_minutes'])
    print(m.summary())
