import json
import sys
from pathlib import Path

cells = [
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '# Statistical Analysis of the Relationship Between AI Tool Usage and Student Academic Performance\n',
            '\n',
            'This notebook performs a professional PME-style analysis on student academic and AI usage data. The goal is to examine whether AI usage patterns are associated with academic performance, and to interpret the findings with proper statistical caution.'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Research Problem\n',
            '\n',
            'With the increasing adoption of AI tools among students, this project investigates whether AI usage patterns are associated with academic performance. The analysis uses descriptive statistics, visualization, hypothesis testing, regression, and clustering to determine whether AI usage alone shows any meaningful relationship with student outcomes.'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Dataset Description\n',
            '\n',
            'The dataset contains 8000 student records and 26 variables across AI usage, academic, behavioral, and demographic categories. The key variables include:'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '| Variable type | Columns |\n',
            '|---|---|\n',
            '| AI Usage Variables | uses_ai, ai_usage_time_minutes, ai_dependency_score, ai_prompts_per_week, ai_generated_content_percentage, ai_tools_used, ai_usage_purpose, ai_ethics_score |\n',
            '| Academic Variables | final_score, last_exam_score, assignment_scores_avg, performance_category, concept_understanding_score, study_consistency_index, attendance_percentage, improvement_rate |\n',
            '| Behavioral Variables | study_hours_per_day, sleep_hours, social_media_hours, tutoring_hours, class_participation_score |\n',
            '| Categorical Variables | gender, grade_level, uses_ai, ai_tools_used, ai_usage_purpose, passed, performance_category |\n'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'import sys\n',
            'from pathlib import Path\n',
            'root = Path("..").resolve()\n',
            'sys.path.insert(0, str(root))\n',
            '\n',
            'import pandas as pd\n',
            'import numpy as np\n',
            'import matplotlib.pyplot as plt\n',
            'import seaborn as sns\n',
            'from scipy.stats import ttest_ind, chi2_contingency, pearsonr\n',
            'from sklearn.linear_model import LinearRegression\n',
            'from sklearn.preprocessing import StandardScaler\n',
            'from sklearn.decomposition import PCA\n',
            'from sklearn.cluster import KMeans\n',
            'from sklearn.metrics import silhouette_score\n',
            '\n',
            'try:\n',
            '    import statsmodels.api as sm\n',
            '    STATS_MODELS_AVAILABLE = True\n',
            'except ImportError:\n',
            '    STATS_MODELS_AVAILABLE = False\n',
            '\n',
            'sns.set(style="whitegrid")\n',
            'plt.rcParams["figure.figsize"] = (10, 6)\n'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'from src.data_loader import load_dataset\n',
            'from src.cleaning import basic_cleaning\n',
            '\n',
            'df = load_dataset()\n',
            'df = basic_cleaning(df)\n',
            'df.head()\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Data Understanding and Initial Checks\n',
            '\n',
            'Inspect the dataset shape, columns, duplicates, missing values, and variable types before analysis.'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'print("Dataset shape:", df.shape)\n',
            'print("Columns:")\n',
            'print(df.columns.tolist())\n',
            'print()\n',
            'print("Duplicate rows:", df.duplicated().sum())\n',
            'print("Missing values:")\n',
            'display(df.isnull().sum())\n',
            'print("Data types:")\n',
            'display(df.dtypes)\n',
            'df.describe(include="all").T\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Data Cleaning and Type Enforcement\n',
            '\n',
            'Ensure categorical flags are numeric where appropriate and handle any necessary type conversions.'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'if set(df["uses_ai"].unique()) <= {0, 1}:\n',
            '    df["uses_ai"] = df["uses_ai"].astype(int)\n',
            'if set(df["passed"].unique()) <= {0, 1}:\n',
            '    df["passed"] = df["passed"].astype(int)\n',
            '\n',
            'df_clean = df.copy()\n',
            'df_clean.head()\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Feature Engineering\n',
            '\n',
            'Create professionally defined usage and performance categories for more meaningful group comparisons.'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'df_clean["AI_Usage_Group"] = pd.cut(\n',
            '    df_clean["ai_usage_time_minutes"],\n',
            '    bins=[-1, 0, 60, 180, df_clean["ai_usage_time_minutes"].max()],\n',
            '    labels=["No AI Usage", "Low AI Usage", "Moderate AI Usage", "High AI Usage"]\n',
            ')\n',
            '\n',
            'df_clean["Performance_Group"] = pd.cut(\n',
            '    df_clean["final_score"],\n',
            '    bins=[0, 50, 70, 85, 100],\n',
            '    labels=["Low", "Average", "Good", "Excellent"]\n',
            ')\n',
            'df_clean[["AI_Usage_Group", "Performance_Group"]].head()\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Exploratory Data Analysis (EDA)\n',
            '\n',
            'Visualize distributions and key relationships with presentation-ready plots.'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'def plot_histogram(series, title, xlabel):\n',
            '    plt.figure(figsize=(9, 5))\n',
            '    sns.histplot(series.dropna(), bins=30, kde=True, color="#2f6f91")\n',
            '    plt.title(title)\n',
            '    plt.xlabel(xlabel)\n',
            '    plt.ylabel("Frequency")\n',
            '    plt.show()\n',
            '\n',
            'def plot_scatter(x, y, title, xlabel, ylabel):\n',
            '    plt.figure(figsize=(9, 5))\n',
            '    sns.scatterplot(x=x, y=y, data=df_clean, alpha=0.5, s=35, color="#137547")\n',
            '    sns.regplot(x=x, y=y, data=df_clean, scatter=False, line_kws={"color": "red"})\n',
            '    plt.title(title)\n',
            '    plt.xlabel(xlabel)\n',
            '    plt.ylabel(ylabel)\n',
            '    plt.show()\n',
            '\n',
            'def plot_box(x, y, title, xlabel, ylabel):\n',
            '    plt.figure(figsize=(9, 5))\n',
            '    sns.boxplot(x=x, y=y, data=df_clean, palette="Set3")\n',
            '    plt.title(title)\n',
            '    plt.xlabel(xlabel)\n',
            '    plt.ylabel(ylabel)\n',
            '    plt.show()\n',
            '\n',
            'def plot_correlation_heatmap(columns):\n',
            '    corr = df_clean[columns].corr()\n',
            '    plt.figure(figsize=(10, 8))\n',
            '    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)\n',
            '    plt.title("Correlation Heatmap: Selected Numeric Variables")\n',
            '    plt.show()\n',
            '\n',
            'plot_histogram(df_clean["final_score"], "Distribution of Final Scores", "Final Score")\n',
            'plot_histogram(df_clean["ai_usage_time_minutes"], "Distribution of AI Usage Time", "AI Usage Time (minutes)")\n',
            'plot_box("AI_Usage_Group", "final_score", "Final Score by AI Usage Group", "AI Usage Group", "Final Score")\n',
            'plot_scatter("study_hours_per_day", "final_score", "Study Hours vs Final Score", "Study Hours per Day", "Final Score")\n',
            'plot_scatter("attendance_percentage", "final_score", "Attendance vs Final Score", "Attendance Percentage", "Final Score")\n',
            'plot_correlation_heatmap([\n',
            '    "final_score",\n',
            '    "last_exam_score",\n',
            '    "assignment_scores_avg",\n',
            '    "ai_usage_time_minutes",\n',
            '    "study_hours_per_day",\n',
            '    "attendance_percentage",\n',
            '    "study_consistency_index",\n',
            '    "sleep_hours"\n',
            '])\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Statistical Testing\n',
            '\n',
            'Evaluate whether AI usage groups differ in academic performance and whether categorical relationships exist.'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '### Hypothesis 1: Independent Sample t-test\n',
            '\n',
            'H₀: There is no significant difference in final academic performance between students who use AI tools and those who do not.\n',
            'H₁: There is a significant difference in final academic performance between these two groups.'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'ai_users = df_clean[df_clean["uses_ai"] == 1]["final_score"]\n',
            'non_ai_users = df_clean[df_clean["uses_ai"] == 0]["final_score"]\n',
            't_stat, p_value = ttest_ind(ai_users, non_ai_users, equal_var=False)\n',
            'print("T-test: AI users vs non-AI users on final score")\n',
            'print("t-statistic =", round(t_stat, 4))\n',
            'print("p-value =", round(p_value, 4))\n',
            'if p_value < 0.05:\n',
            '    print("Reject H0: There is a statistically significant difference.")\n',
            'else:\n',
            '    print("Fail to reject H0: No statistically significant difference found.")\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '### Chi-Square Test\n',
            '\n',
            'Check whether AI usage group and performance category are associated.'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'contingency_table = pd.crosstab(df_clean["AI_Usage_Group"], df_clean["Performance_Group"])\n',
            'display(contingency_table)\n',
            'chi2, p, dof, expected = chi2_contingency(contingency_table)\n',
            'print("Chi-square statistic:", round(chi2, 4))\n',
            'print("p-value:", round(p, 4))\n',
            'print("Degrees of freedom:", dof)\n',
            'contingency_table.plot(kind="bar", figsize=(10, 6), stacked=False)\n',
            'plt.title("Performance Group Distribution Across AI Usage Groups")\n',
            'plt.xlabel("AI Usage Group")\n',
            'plt.ylabel("Number of Students")\n',
            'plt.legend(title="Performance Group", loc="upper right")\n',
            'plt.tight_layout()\n',
            'plt.show()\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '### Pearson Correlation\n',
            '\n',
            'Measure the linear relationship between AI usage time and final score.'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'corr, p_corr = pearsonr(df_clean["ai_usage_time_minutes"], df_clean["final_score"])\n',
            'print("Pearson correlation between AI usage time and final score")\n',
            'print("r =", round(corr, 4))\n',
            'print("p-value =", round(p_corr, 4))\n',
            'if abs(corr) < 0.1:\n',
            '    print("The relationship is very weak and does not indicate a meaningful linear association.")\n',
            'elif corr > 0:\n',
            '    print("A weak positive relationship is present.")\n',
            'else:\n',
            '    print("A weak negative relationship is present.")\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Regression Analysis\n',
            '\n',
            'Fit a regression model using AI usage and behavioral predictors to explain final score variation.'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'predictor_columns = [\n',
            '    "ai_usage_time_minutes",\n',
            '    "ai_dependency_score",\n',
            '    "ai_prompts_per_week",\n',
            '    "study_hours_per_day",\n',
            '    "attendance_percentage",\n',
            '    "sleep_hours",\n',
            '    "social_media_hours",\n',
            '    "study_consistency_index",\n',
            '    "class_participation_score"\n',
            ']\n',
            'X = df_clean[predictor_columns].copy()\n',
            'y = df_clean["final_score"]\n',
            '\n',
            'if STATS_MODELS_AVAILABLE:\n',
            '    X_sm = sm.add_constant(X)\n',
            '    ols_model = sm.OLS(y, X_sm).fit()\n',
            '    print(ols_model.summary())\n',
            '    regression_results = pd.DataFrame({\n',
            '        "Feature": ols_model.params.index,\n',
            '        "Coefficient": ols_model.params.values,\n',
            '        "P-value": ols_model.pvalues.values\n',
            '    })\n',
            '    display(regression_results)\n',
            'else:\n',
            '    model = LinearRegression()\n',
            '    model.fit(X, y)\n',
            '    coefficients = pd.Series(model.coef_, index=X.columns)\n',
            '    print("Statsmodels is not installed. Using sklearn LinearRegression as fallback.")\n',
            '    print("Intercept:", round(model.intercept_, 4))\n',
            '    print("Coefficients:")\n',
            '    print(coefficients.round(4))\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Clustering Analysis\n',
            '\n',
            'Use K-Means clustering and PCA visualization to identify student segments based on AI usage and academic features.'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'cluster_features = [\n',
            '    "ai_usage_time_minutes",\n',
            '    "last_exam_score",\n',
            '    "study_hours_per_day",\n',
            '    "attendance_percentage"\n',
            ']\n',
            'scaled_data = StandardScaler().fit_transform(df_clean[cluster_features])\n',
            'kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)\n',
            'df_clean["Cluster"] = kmeans.fit_predict(scaled_data)\n',
            'sil_score = silhouette_score(scaled_data, df_clean["Cluster"])\n',
            'print("Silhouette Score:", round(sil_score, 4))\n',
            '\n',
            'pca = PCA(n_components=2)\n',
            'pca_components = pca.fit_transform(scaled_data)\n',
            'df_clean["PCA1"] = pca_components[:, 0]\n',
            'df_clean["PCA2"] = pca_components[:, 1]\n',
            '\n',
            'plt.figure(figsize=(9, 6))\n',
            'sns.scatterplot(x="PCA1", y="PCA2", hue="Cluster", palette="Set2", data=df_clean, alpha=0.6, s=40)\n',
            'plt.title("K-Means Clusters Visualized Using PCA")\n',
            'plt.xlabel("Principal Component 1")\n',
            'plt.ylabel("Principal Component 2")\n',
            'plt.legend(title="Cluster")\n',
            'plt.show()\n'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'cluster_summary = df_clean.groupby("Cluster")[cluster_features + ["final_score", "sleep_hours", "social_media_hours"]].mean()\n',
            'display(cluster_summary.round(2))\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Qualitative and Categorical Analysis\n',
            '\n',
            'Analyze key categorical variables such as AI usage purpose, tools used, and performance category to add qualitative context to the statistical results.'
        ]
    },
    {
        'cell_type': 'python',
        'metadata': {},
        'source': [
            'plt.figure(figsize=(10, 5))\n',
            'df_clean["ai_usage_purpose"].value_counts().plot(kind="bar", color="#4c72b0")\n',
            'plt.title("Common Purposes of AI Usage")\n',
            'plt.xlabel("AI Usage Purpose")\n',
            'plt.ylabel("Number of Students")\n',
            'plt.tight_layout()\n',
            'plt.show()\n',
            '\n',
            'pd.crosstab(df_clean["ai_usage_purpose"], df_clean["performance_category"]).head()\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Findings and Interpretation\n',
            '\n',
            'Summarize the key results of the analysis and ensure the conclusion reflects the actual statistical evidence.'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '- The t-test result compares AI users and non-AI users on final score. A high p-value indicates no statistically significant difference.\n',
            '- The chi-square test compares AI usage group and performance group. A high p-value indicates no strong categorical association.\n',
            '- The Pearson correlation between AI usage time and final score is very weak, indicating AI usage time alone is not a meaningful linear predictor of academic performance.\n',
            '- Regression analysis should focus on multiple predictors. Academic performance appears to depend on study habits, attendance, consistency, and other factors beyond AI usage.\n',
            '- Clustering reveals student segments, and PCA visualization helps make cluster structure understandable. Clusters should be interpreted by their mean feature values rather than by AI usage alone.\n'
        ]
    },
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Conclusion\n',
            '\n',
            'The analysis did not find strong statistical evidence that AI tool usage alone significantly affects academic performance in this dataset. The best interpretation is that academic outcomes are influenced by a combination of behavioral and academic factors such as study hours, attendance, study consistency, and participation. Therefore, AI tools may support learning when used alongside disciplined study practices, but AI usage on its own is not sufficient to predict better performance.'
        ]
    }
]

nb = {
    'cells': cells,
    'metadata': {
        'kernelspec': {
            'display_name': 'Python 3',
            'language': 'python',
            'name': 'python3'
        },
        'language_info': {
            'name': 'python',
            'version': sys.version.split()[0]
        }
    },
    'nbformat': 4,
    'nbformat_minor': 5
}

path = Path('notebooks/pme_complete_project_notebook.ipynb')
with path.open('w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print('Rewrote notebook with improved PME structure.')
