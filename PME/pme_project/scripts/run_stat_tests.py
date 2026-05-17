import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_dataset
from src.cleaning import basic_cleaning
from src.stat_tests import create_groups, t_test_between_groups, chi_square_test, pearson_correlation
from src.viz import plot_hist, plot_scatter_with_reg, plot_box_by_group, plot_corr_heatmap


def main():
    df = basic_cleaning(load_dataset())
    df = create_groups(df)

    print('Running statistical tests on dataset...')
    tres = t_test_between_groups(df, 'AI_Group', 'last_exam_score')
    print('\nT-test result:')
    print(tres)

    chi = chi_square_test(df, 'AI_Group', 'Performance')
    print('\nChi-square result:')
    print(chi)

    pear = pearson_correlation(df, 'ai_usage_time_minutes', 'last_exam_score')
    print('\nPearson correlation:')
    print(pear)

    # Quick plots
    print('\nGenerating sample plots...')
    plot_hist(df, 'ai_usage_time_minutes')
    plot_scatter_with_reg(df, 'ai_usage_time_minutes', 'last_exam_score')
    plot_box_by_group(df, 'AI_Group', 'last_exam_score')
    plot_corr_heatmap(df)

if __name__ == '__main__':
    main()
