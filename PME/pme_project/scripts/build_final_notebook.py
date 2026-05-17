import json
from pathlib import Path

nb_path = Path('notebooks/pme_complete_project_notebook.ipynb')

cells = []

def md(src_lines):
    return {
        'cell_type': 'markdown',
        'metadata': {'language': 'markdown'},
        'source': src_lines
    }

def code(src_lines):
    return {
        'cell_type': 'code',
        'metadata': {'language': 'python'},
        'source': src_lines
    }

# 1 Title
cells.append(md([
    '# Statistical Analysis of the Relationship Between AI Tool Usage and Student Academic Performance'
]))

# 2 Research Problem
cells.append(md([
    '## Research Problem',
    '',
    'AI tools are increasingly used by students for studying, assignments, and exam preparation. This project investigates whether AI tool usage is associated with academic performance. Importantly, this is an observational analysis of association (not causation).',
    '',
    'We use descriptive statistics, visualization, hypothesis testing, multiple regression, and clustering to explore relationships and generate evidence-based interpretations.'
]))

# 3 Dataset description
cells.append(md([
    '## Dataset Description',
    '',
    'The dataset contains records for students and the following grouped variables:',
    '',
    '| Variable group | Columns |',
    '|---|---|',
    '| AI usage variables | `uses_ai`, `ai_usage_time_minutes`, `ai_dependency_score`, `ai_prompts_per_week`, `ai_generated_content_percentage`, `ai_tools_used`, `ai_usage_purpose`, `ai_ethics_score` |',
    '| Academic performance variables | `final_score`, `last_exam_score`, `assignment_scores_avg`, `performance_category`, `passed`, `concept_understanding_score` |',
    '| Behavioural variables | `study_hours_per_day`, `sleep_hours`, `social_media_hours`, `tutoring_hours`, `class_participation_score`, `study_consistency_index`, `attendance_percentage`, `improvement_rate` |',
    '| Categorical / demographic | `student_id`, `age`, `gender`, `grade_level` |'
]))

# 4 Methods (brief)
cells.append(md([
    '## Methods',
    '',
    '- Data: observational cross-sectional dataset. No causal claims are made.',
    '- Preprocessing: type enforcement, duplicate removal, and safe handling of missing values. Modeling drops rows with missing values in model features.',
    '- Analysis: EDA → hypothesis tests (t-test, chi-square, Pearson) → multiple regression with diagnostics → clustering (KMeans + PCA).',
    '- Reproducibility: use `requirements.txt` and `README.md`. The notebook includes diagnostic checks to support robust inference.'
]))

# 5 Imports and settings
cells.append(code([
    "import warnings",
    "warnings.filterwarnings('ignore')",
    "import sys",
    "from pathlib import Path",
    "root = Path('..').resolve()",
    "sys.path.insert(0, str(root))",
    "import pandas as pd",
    "import numpy as np",
    "import matplotlib.pyplot as plt",
    "import seaborn as sns",
    "from scipy.stats import ttest_ind, chi2_contingency, pearsonr, shapiro, levene",
    "import scipy.stats as stats",
    "from sklearn.preprocessing import StandardScaler",
    "from sklearn.decomposition import PCA",
    "from sklearn.cluster import KMeans",
    "from sklearn.metrics import silhouette_score",
    "sns.set(style='whitegrid')",
    "plt.rcParams['figure.figsize'] = (10,6)"
]))

# 6 Load data (with fallback)
cells.append(code([
    "# Load dataset using project loader if available, else read CSV directly",
    "try:",
    "    from src.data_loader import load_dataset",
    "    df = load_dataset()",
    "    print('Loaded dataset via src.data_loader.load_dataset()')",
    "except Exception as e:",
    "    print('src.data_loader unavailable, falling back to pandas.read_csv:', e)",
    "    df = pd.read_csv(Path('..') / 'ai_impact_student_performance_dataset.csv')",
    "print('Initial rows, cols:', df.shape)",
    "df.head()"
]))

# 7 Data understanding & checks
cells.append(code([
    "# Basic dataset checks",
    "print('Shape:', df.shape)",
    "print('\nColumns:')",
    "print(df.columns.tolist())",
    "print('\nMissing values:')",
    "display(df.isna().sum())",
    "print('\nDuplicate rows:', df.duplicated().sum())",
    "print('\nData types:')",
    "display(df.dtypes)",
    "df.describe(include='all').T"
]))

# 8 Data cleaning
cells.append(code([
    "# Data cleaning steps: remove duplicates and enforce numeric types for known numeric columns",
    "df_clean = df.copy()",
    "# Remove exact duplicate rows (if any)",
    "before = len(df_clean)",
    "df_clean = df_clean.drop_duplicates().reset_index(drop=True)",
    "after = len(df_clean)",
    "print(f'Removed {before-after} duplicate rows')",
    "# Columns expected numeric (be conservative)",
    "numeric_cols = [",
    "    'age','study_hours_per_day','ai_usage_time_minutes','ai_dependency_score','ai_prompts_per_week',",
    "    'ai_generated_content_percentage','ai_ethics_score','last_exam_score','assignment_scores_avg',",
    "    'attendance_percentage','concept_understanding_score','study_consistency_index','improvement_rate','sleep_hours',",
    "    'social_media_hours','tutoring_hours','class_participation_score','final_score'",
    "]",
    "for c in numeric_cols:",
    "    if c in df_clean.columns:",
    "        df_clean[c] = pd.to_numeric(df_clean[c], errors='coerce')",
    "# Safely convert uses_ai and passed to integer flags when appropriate",
    "def to_binary_int(col):",
    "    if col not in df_clean.columns:",
    "        return",
    "    vals = set(df_clean[col].dropna().unique())",
    "    if vals <= {0,1}:",
    "        df_clean[col] = df_clean[col].astype('Int64')",
    "    elif vals <= {'Yes','No','yes','no'}:",
    "        df_clean[col] = df_clean[col].map({'Yes':1,'yes':1,'No':0,'no':0}).astype('Int64')",
    "    else:",
    "        # leave as-is; will handle in analysis where needed",
    "        pass",
    "to_binary_int('uses_ai')",
    "to_binary_int('passed')",
    "print('After type enforcement, dtypes:')",
    "display(df_clean.dtypes)",
    "print('\nMissing after coercion (sample):')",
    "display(df_clean[numeric_cols].isna().sum().sort_values(ascending=False).head(10))",
    "# Note: we will drop rows with missing values for specific analyses as needed (documented in Methods)",
    "df_clean.head()"
]))

# 9 Feature engineering - safe binning
cells.append(code([
    "# Feature engineering: create AI_Usage_Group and Performance_Group with safe binning",
    "max_ai = int(df_clean['ai_usage_time_minutes'].max(skipna=True)) if 'ai_usage_time_minutes' in df_clean.columns else 0",
    "ai_upper = max_ai + 1",
    "bins_ai = [-1, 0, 60, 180, ai_upper]",
    "labels_ai = ['No AI Usage', 'Low AI Usage', 'Moderate AI Usage', 'High AI Usage']",
    "df_clean['AI_Usage_Group'] = pd.cut(df_clean['ai_usage_time_minutes'], bins=bins_ai, labels=labels_ai, include_lowest=True)",
    "# Performance groups based on final_score",
    "max_score = int(df_clean['final_score'].max(skipna=True)) if 'final_score' in df_clean.columns else 100",
    "score_upper = max(100, max_score) + 1",
    "bins_score = [0, 50, 70, 85, score_upper]",
    "labels_score = ['Low', 'Average', 'Good', 'Excellent']",
    "df_clean['Performance_Group'] = pd.cut(df_clean['final_score'], bins=bins_score, labels=labels_score, include_lowest=True)",
    "df_clean[['ai_usage_time_minutes','AI_Usage_Group','final_score','Performance_Group']].head()"
]))

# 10 EDA plotting helpers
cells.append(code([
    "def plot_histogram(series, title, xlabel, bins=30):",
    "    plt.figure(figsize=(9,5))",
    "    sns.histplot(series.dropna(), bins=bins, kde=True, color='#2f6f91')",
    "    plt.title(title)",
    "    plt.xlabel(xlabel)",
    "    plt.ylabel('Frequency')",
    "    plt.show()",
    "",
    "def plot_count(col, title, xlabel):",
    "    plt.figure(figsize=(8,5))",
    "    sns.countplot(y=col, data=df_clean, order=df_clean[col].value_counts().index, palette='Set2')",
    "    plt.title(title)",
    "    plt.xlabel(xlabel)",
    "    plt.ylabel(col)",
    "    plt.show()",
    "",
    "def plot_box(group, value, title=None):",
    "    plt.figure(figsize=(9,5))",
    "    sns.boxplot(x=group, y=value, data=df_clean, palette='Set3')",
    "    plt.title(title or f'{value} by {group}')",
    "    plt.xlabel(group)",
    "    plt.ylabel(value)",
    "    plt.show()",
    "",
    "def plot_scatter(x, y, title=None):",
    "    plt.figure(figsize=(9,5))",
    "    sns.scatterplot(x=x, y=y, data=df_clean, alpha=0.6, s=30)",
    "    sns.regplot(x=x, y=y, data=df_clean, scatter=False, line_kws={'color':'red'})",
    "    plt.title(title or f'{y} vs {x}')",
    "    plt.xlabel(x)",
    "    plt.ylabel(y)",
    "    plt.show()",
    "",
    "def plot_bar_series(series, title, xlabel):",
    "    plt.figure(figsize=(10,5))",
    "    series = series.dropna().astype(str).value_counts()",
    "    sns.barplot(x=series.values, y=series.index, palette='Blues_d')",
    "    plt.title(title)",
    "    plt.xlabel(xlabel)",
    "    plt.ylabel('')",
    "    plt.show()",
    "",
    "def plot_corr_heatmap(cols):",
    "    corr = df_clean[cols].corr()",
    "    plt.figure(figsize=(10,8))",
    "    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)",
    "    plt.title('Correlation heatmap (selected numeric variables)')",
    "    plt.show()"
]))

# 11 Produce the requested plots (grouped to avoid too many separate cells)
# Distribution of final_score and ai_usage_time_minutes
cells.append(code([
    "plot_histogram(df_clean['final_score'], 'Distribution of Final Scores', 'Final Score')",
    "plot_histogram(df_clean['ai_usage_time_minutes'], 'Distribution of AI Usage Time (minutes)', 'AI Usage Time (minutes)')"
]))

# Count plot of uses_ai and boxplot of final_score by AI_Usage_Group
cells.append(code([
    "plot_count('uses_ai', 'Count of AI Tool Usage (uses_ai)', 'Count')",
    "plot_box('AI_Usage_Group', 'final_score', 'Final Score by AI Usage Group')"
]))

# Scatter plots: study_hours, attendance, ai_dependency
cells.append(code([
    "plot_scatter('study_hours_per_day', 'final_score', 'Study Hours per Day vs Final Score')",
    "plot_scatter('attendance_percentage', 'final_score', 'Attendance Percentage vs Final Score')",
    "plot_scatter('ai_dependency_score', 'final_score', 'AI Dependency Score vs Final Score')"
]))

# Bar charts: ai_usage_purpose and ai_tools_used
cells.append(code([
    "plot_bar_series(df_clean['ai_usage_purpose'], 'Common Purposes of AI Usage', 'Number of Students')",
    "plot_bar_series(df_clean['ai_tools_used'], 'Most Common AI Tools Used (single-entry)', 'Number of Students')"
]))

# Correlation heatmap using important numeric variables
cells.append(code([
    "numeric_for_corr = [",
    "    'final_score','last_exam_score','assignment_scores_avg','ai_usage_time_minutes',",
    "    'ai_dependency_score','study_hours_per_day','attendance_percentage','study_consistency_index','sleep_hours'",
    "]",
    "numeric_for_corr = [c for c in numeric_for_corr if c in df_clean.columns]",
    "plot_corr_heatmap(numeric_for_corr)"
]))

# Performance distribution by AI_Usage_Group
cells.append(code([
    "perf_ct = pd.crosstab(df_clean['AI_Usage_Group'], df_clean['Performance_Group'])",
    "perf_ct.plot(kind='bar', stacked=False, figsize=(10,6))",
    "plt.title('Performance Group Distribution Across AI Usage Groups')",
    "plt.xlabel('AI Usage Group')",
    "plt.ylabel('Number of Students')",
    "plt.tight_layout()",
    "plt.show()"
]))

# 12 Statistical tests: t-test (Welch) with hypotheses in markdown
cells.append(md([
    "### Hypothesis: Independent-sample t-test (Welch)",
    "- H0: There is no significant difference in final scores between AI users and non-AI users.",
    "- H1: There is a significant difference in final scores between AI users and non-AI users."
]))

cells.append(code([
    "ai_users = df_clean[df_clean['uses_ai']==1]['final_score'].dropna() if 'uses_ai' in df_clean.columns else pd.Series(dtype=float)",
    "non_ai_users = df_clean[df_clean['uses_ai']==0]['final_score'].dropna() if 'uses_ai' in df_clean.columns else pd.Series(dtype=float)",
    "from scipy.stats import ttest_ind",
    "if len(ai_users)>1 and len(non_ai_users)>1:",
    "    t_stat, p_value = ttest_ind(ai_users, non_ai_users, equal_var=False)",
    "    print('T-test (Welch): AI users vs non-AI users on final_score')",
    "    print('t-statistic =', round(t_stat,4))",
    "    print('p-value =', round(p_value,4))",
    "else:",
    "    t_stat, p_value = (None, None)",
    "    print('Not enough data to run t-test')"
]))

cells.append(md([
    "**Interpretation:**",
    "The t-test compares means between students who reported using AI tools and those who did not. A p-value greater than 0.05 indicates we fail to reject the null hypothesis, meaning there is no statistically significant difference in final scores between the two groups."
]))

# 13 Chi-square: AI_Usage_Group vs Performance_Group
cells.append(code([
    "contingency = pd.crosstab(df_clean['AI_Usage_Group'], df_clean['Performance_Group'])",
    "from scipy.stats import chi2_contingency",
    "chi2, p, dof, expected = chi2_contingency(contingency)",
    "print('Chi-square test: AI_Usage_Group vs Performance_Group')",
    "print('chi2 =', round(chi2,4))",
    "print('p-value =', round(p,4))",
    "print('degrees of freedom =', dof)",
    "print('\nObserved contingency table:')",
    "display(contingency)",
    "print('\nExpected frequencies:')",
    "display(pd.DataFrame(expected, index=contingency.index, columns=contingency.columns))",
    "# Plot contingency as bar chart",
    "contingency.plot(kind='bar', figsize=(10,6))",
    "plt.title('Performance Group by AI Usage Group')",
    "plt.xlabel('AI Usage Group')",
    "plt.ylabel('Count')",
    "plt.tight_layout()",
    "plt.show()"
]))

cells.append(md([
    "**Interpretation:**",
    "A high p-value (p > 0.05) indicates no statistically significant association between AI usage group and performance category; the distribution of performance categories is similar across AI usage groups."
]))

# 14 Pearson correlation
a_corr_code = [
    "# Pearson correlation between AI usage time and final_score",
    "if 'ai_usage_time_minutes' in df_clean.columns and 'final_score' in df_clean.columns:",
    "    x = df_clean['ai_usage_time_minutes']",
    "    y = df_clean['final_score']",
    "    mask = x.notna() & y.notna()",
    "    if mask.sum() > 2:",
    "        r, p = pearsonr(x[mask], y[mask])",
    "        print('Pearson r =', round(r,4))",
    "        print('p-value =', round(p,4))",
    "        # 95% CI via Fisher z",
    "        import numpy as np",
    "        z = np.arctanh(r)",
    "        se = 1/np.sqrt(mask.sum()-3)",
    "        z_crit = stats.norm.ppf(0.975)",
    "        lo = np.tanh(z - z_crit*se)",
    "        hi = np.tanh(z + z_crit*se)",
    "        print('95% CI = ({:.4f}, {:.4f})'.format(lo,hi))",
    "    else:",
    "        print('Not enough paired observations for Pearson correlation')
]
cells.append(code(a_corr_code))

cells.append(md([
    "**Interpretation:**",
    "A correlation coefficient close to 0 (e.g., r ≈ 0) indicates an extremely weak linear association; AI usage time alone does not meaningfully predict final score."
]))

# 15 Regression: statsmodels OLS with diagnostics
cells.append(code([
    "# Multiple regression with diagnostics (statsmodels if available)",
    "predictors = [",
    "    'ai_usage_time_minutes','ai_dependency_score','ai_prompts_per_week','study_hours_per_day',",
    "    'attendance_percentage','sleep_hours','social_media_hours','study_consistency_index','class_participation_score'",
    "]",
    "# Keep only available predictors",
    "predictors = [p for p in predictors if p in df_clean.columns]",
    "data = df_clean[predictors + ['final_score']].dropna()",
    "print('Regression rows (after dropna):', data.shape[0])",
    "if data.shape[0] > 10:",
    "    X = data[predictors]",
    "    y = data['final_score']",
    "    # ensure numeric",
    "    X = X.apply(pd.to_numeric, errors='coerce')",
    "    y = pd.to_numeric(y, errors='coerce')",
    "    try:",
    "        import statsmodels.api as sm",
    "        X_sm = sm.add_constant(X)",
    "        model = sm.OLS(y, X_sm).fit()",
    "        print(model.summary())",
    "        # Coefficient table with p-values and CIs",
    "        coef_table = pd.concat([model.params, model.bse, model.pvalues, model.conf_int()], axis=1)",
    "        coef_table.columns = ['coef','std_err','p_value','ci_lower','ci_upper']",
    "        display(coef_table)",
    "        # VIF",
    "        from statsmodels.stats.outliers_influence import variance_inflation_factor",
    "        vif_df = pd.DataFrame({'feature': X_sm.columns, 'VIF': [variance_inflation_factor(X_sm.values, i) for i in range(X_sm.shape[1])]})",
    "        display(vif_df)",
    "        # Residual diagnostics",
    "        resid = model.resid",
    "        fitted = model.fittedvalues",
    "        from statsmodels.stats.diagnostic import het_breuschpagan",
    "        lm, lm_pvalue, fvalue, f_pvalue = het_breuschpagan(resid, X_sm)",
    "        print('Breusch-Pagan: LM stat={:.4f}, p={:.4f}'.format(lm, lm_pvalue))",
    "        from statsmodels.stats.stattools import durbin_watson",
    "        print('Durbin-Watson:', durbin_watson(resid))",
    "        # Residual plots",
    "        import matplotlib.pyplot as plt",
    "        plt.figure(figsize=(12,10))",
    "        plt.subplot(2,2,1)",
    "        plt.scatter(fitted, resid, alpha=0.5)",
    "        plt.axhline(0, color='red', linestyle='--')",
    "        plt.xlabel('Fitted')",
    "        plt.ylabel('Residuals')",
    "        plt.title('Residuals vs Fitted')",
    "        plt.subplot(2,2,2)",
    "        stats.probplot(resid, dist='norm', plot=plt)",
    "        plt.title('QQ plot of residuals')",
    "        plt.subplot(2,2,3)",
    "        plt.hist(resid, bins=30)",
    "        plt.title('Residuals histogram')",
    "        plt.subplot(2,2,4)",
    "        plt.text(0.1, 0.5, f'R-squared = {model.rsquared:.3f}\nAdj R-squared = {model.rsquared_adj:.3f}', fontsize=12)",
    "        plt.axis('off')",
    "        plt.tight_layout()",
    "        plt.show()",
    "    except Exception as e:",
    "        print('statsmodels not available or failed:', e)",
    "        from sklearn.linear_model import LinearRegression",
    "        lr = LinearRegression()",
    "        lr.fit(X, y)",
    "        coefs = pd.Series(lr.coef_, index=X.columns)",
    "        print('Sklearn LinearRegression fallback')",
    "        print('Intercept:', lr.intercept_)",
    "        print(coefs)"
else:
    cells.append(code(["print('Not enough rows for regression after dropna')"]))
]))

# 16 Clustering: expanded features and PCA visualization
cells.append(code([
    "cluster_features = [",
    "    'ai_usage_time_minutes','ai_dependency_score','ai_prompts_per_week','study_hours_per_day',",
    "    'attendance_percentage','sleep_hours','social_media_hours','study_consistency_index','class_participation_score','final_score'",
    "]",
    "cluster_features = [c for c in cluster_features if c in df_clean.columns]",
    "X_cluster = df_clean[cluster_features].dropna()",
    "print('Rows available for clustering:', X_cluster.shape[0])",
    "if X_cluster.shape[0] > 10:",
    "    scaler = StandardScaler()",
    "    Xc = scaler.fit_transform(X_cluster)",
    "    # Elbow method",
    "    inertias = []",
    "    K_range = range(2,7)",
    "    for k in K_range:",
    "        kmeans_k = KMeans(n_clusters=k, random_state=42, n_init=10)",
    "        kmeans_k.fit(Xc)",
    "        inertias.append(kmeans_k.inertia_)",
    "    plt.figure(figsize=(8,4))",
    "    plt.plot(list(K_range), inertias, '-o')",
    "    plt.xlabel('k')",
    "    plt.ylabel('Inertia')",
    "    plt.title('Elbow method for K selection')",
    "    plt.show()",
    "    # Fit KMeans with k=3",
    "    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)",
    "    labels = kmeans.fit_predict(Xc)",
    "    df_clustered = X_cluster.copy()",
    "    df_clustered['Cluster'] = labels",
    "    print('Cluster counts:')",
    "    print(df_clustered['Cluster'].value_counts())",
    "    # silhouette score",
    "    try:",
    "        sil = silhouette_score(Xc, labels)",
    "        print('Silhouette score:', round(sil,4))",
    "    except Exception:",
    "        pass",
    "    # cluster summary",
    "    cluster_summary = df_clustered.groupby('Cluster').mean()",
    "    display(cluster_summary.round(2))",
    "    # PCA for 2D visualization",
    "    pca = PCA(n_components=2)",
    "    pcs = pca.fit_transform(Xc)",
    "    df_clustered['PCA1'] = pcs[:,0]",
    "    df_clustered['PCA2'] = pcs[:,1]",
    "    plt.figure(figsize=(9,6))",
    "    sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', palette='Set2', data=df_clustered, alpha=0.7, s=40)",
    "    centroids = pca.transform(kmeans.cluster_centers_)",
    "    plt.scatter(centroids[:,0], centroids[:,1], c='black', s=200, marker='X')",
    "    for i,(x,y) in enumerate(centroids):",
    "        plt.text(x,y,f'Centroid {i}', fontsize=9, weight='bold')",
    "    plt.title('KMeans clusters visualized with PCA')",
    "    plt.show()",
    "else:",
    "    print('Not enough rows for clustering analysis')"
]))

# 17 Cluster interpretation (programmatic short descriptions)
cells.append(code([
    "try:",
    "    cs = cluster_summary",
    "    print('Cluster interpretation (based on means):')",
    "    for idx, row in cs.iterrows():",
    "        score = row.get('final_score', np.nan)",
    "        ai_time = row.get('ai_usage_time_minutes', np.nan)",
    "        study = row.get('study_hours_per_day', np.nan)",
    "        desc = []",
    "        if not np.isnan(ai_time):",
    "            if ai_time > cs['ai_usage_time_minutes'].mean():",
    "                desc.append('higher AI usage')",
    "            else:",
    "                desc.append('lower AI usage')",
    "        if not np.isnan(score):",
    "            if score > cs['final_score'].mean():",
    "                desc.append('higher performance')",
    "            else:",
    "                desc.append('lower performance')",
    "        print(f'Cluster {idx}: ' + ', '.join(desc))",
    "except Exception:",
    "    print('Cluster summary not available for interpretation')"
]))

# 18 Categorical / qualitative analysis
cells.append(code([
    "# Categorical analysis: value counts and crosstabs",
    "cats = ['ai_tools_used','ai_usage_purpose','performance_category','gender','grade_level']",
    "for c in cats:",
    "    if c in df_clean.columns:",
    "        print('\nTop values for', c)",
    "        display(df_clean[c].value_counts().head(10))",
    "        plot_bar_series(df_clean[c], f'Top categories: {c}', 'Count')",
    "# Crosstab: ai_usage_purpose vs performance_category",
    "if 'ai_usage_purpose' in df_clean.columns and 'performance_category' in df_clean.columns:",
    "    ct = pd.crosstab(df_clean['ai_usage_purpose'], df_clean['performance_category'])",
    "    display(ct.head())",
    "    ct.plot(kind='bar', figsize=(12,6))",
    "    plt.title('AI usage purpose vs performance category')",
    "    plt.tight_layout()",
    "    plt.show()"
]))

# 19 Findings and interpretation (markdown)
cells.append(md([
    '## Findings',
    '',
    '- Descriptive EDA highlights distributions and relationships; no strong univariate signal linking AI usage time to higher final scores.',
    '- Independent-sample t-test (Welch) did not find a statistically significant difference in final scores between AI users and non-users (p > 0.05).',
    '- Chi-square test found no significant association between AI usage groups and performance categories.',
    '- Pearson correlation between AI usage time and final score is extremely weak (r close to 0).',
    '- Multiple regression shows that behavioral predictors (study hours, attendance, consistency) explain more variance in final score than AI usage alone; check coefficient table for significant predictors and their effect sizes.',
    '- Clustering identifies student segments; interpret clusters by their mean feature values rather than labeling by AI usage alone.'
]))

# 20 Conclusion (as requested)
cells.append(md([
    '## Conclusion',
    '',
    'The study analyzed the relationship between AI tool usage and student academic performance using descriptive statistics, visualization, hypothesis testing, regression analysis, and clustering. The t-test showed no statistically significant difference in final scores between AI users and non-AI users. The chi-square test also indicated no significant association between AI usage groups and performance categories. Pearson correlation showed an extremely weak relationship between AI usage time and final score. Therefore, the findings suggest that AI usage alone does not significantly determine academic performance. Academic outcomes appear to be influenced by multiple factors such as study hours, attendance, study consistency, class participation, sleep, and social media usage. AI tools may support learning, but their effectiveness depends on disciplined and meaningful use rather than usage time alone.'
]))

# 21 Future scope
cells.append(md([
    '## Future Scope',
    '',
    '- Use larger and institutionally representative survey data.',
    '- Compare results across institutions, branches, and year-groups.',
    '- Perform longitudinal studies to track change over time.',
    "- Complement quantitative analysis with qualitative interviews to understand how students use AI tools (quality vs quantity).",
    '- Study ethical implications and proper guidance for AI-assisted learning.'
]))

# 22 Limitations
cells.append(md([
    '## Limitations',
    '',
    '- Observational dataset: associations do not imply causation.',
    '- Self-reported AI usage or tool counts may be biased or noisy.',
    '- AI usage time does not capture the quality or context of AI use.',
    '- Unmeasured confounders may influence academic outcomes.'
]))

# 23 Final checklist
cells.append(md([
    '## Final Checklist',
    '',
    '- [x] Dataset loaded',
    '- [x] Data cleaned',
    '- [x] EDA completed',
    '- [x] Statistical tests completed (t-test, chi-square, Pearson)',
    '- [x] Regression completed with diagnostics',
    '- [x] Clustering completed',
    '- [x] Visualizations added',
    '- [x] Findings interpreted',
    '- [x] Conclusion written'
]))

nb = {
    'cells': cells,
    'metadata': {
        'kernelspec': {
            'display_name': 'Python 3',
            'language': 'python',
            'name': 'python3'
        },
        'language_info': {
            'name': 'python'
        }
    },
    'nbformat': 4,
    'nbformat_minor': 5
}

nb_path.parent.mkdir(parents=True, exist_ok=True)
nb_path.write_text(json.dumps(nb, indent=2), encoding='utf-8')
print('Wrote notebook to', nb_path)
