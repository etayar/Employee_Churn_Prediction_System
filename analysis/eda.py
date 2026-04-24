from typing import Any
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_data


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table of missing values per column."""
    missing_summary = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().sum() / len(df)) * 100
    }).sort_values("missing_count", ascending=False)

    return missing_summary[missing_summary["missing_count"] > 0]


def _detect_outliers_iqr(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """
    IQR (Interquartile Range)
    **Definition:**
    IQR measures the spread of the middle 50% of the data:
    IQR = Q3 - Q1, where Q1 is the 25th percentile and Q3 is the 75th percentile.
    A common rule flags outliers below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.

    **Pros:**
    - Robust to extreme values
    - Works well for skewed distributions
    - Does not assume normality

    **Cons:**
    - May flag many values in long-tailed data
    - Less informative as a standardized distance from the center
    """

    outliers = {}
    for col in df.columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        values = df.loc[mask, col]

        outliers[col] = {
            "method": "iqr",
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "threshold": np.nan,
            "outlier_count": int(mask.sum()),
            "outlier_percent": float(mask.mean() * 100),
            "outlier_indices": values.index.tolist(),
            "outlier_values": values.tolist(),
        }

    return outliers


def _detect_outliers_zscore(
    df: pd.DataFrame,
    threshold: float = 3.0,
) -> dict[str, dict[str, Any]]:
    """
    Z-score
    **Definition:**
    Z-score measures how far a value is from the mean in units of standard deviation:
    z = (x - mean) / std
    A common rule flags outliers when |z| > 3.

    **Pros:**
    - Easy to interpret
    - Useful for roughly normal distributions
    - Provides a standardized distance measure

    **Cons:**
    - Sensitive to extreme values
    - Less reliable for skewed distributions
    - Mean and standard deviation can be distorted by outliers
    """

    outliers = {}
    for col in df.columns:
        mean = df[col].mean()
        std = df[col].std()

        if std == 0 or pd.isna(std):
            outliers[col] = {
                "method": "zscore",
                "lower_bound": np.nan,
                "upper_bound": np.nan,
                "threshold": threshold,
                "outlier_count": 0,
                "outlier_percent": 0.0,
                "outlier_indices": [],
                "outlier_values": [],
            }
            continue

        z_scores = (df[col] - mean) / std
        mask = np.abs(z_scores) > threshold
        values = df.loc[mask, col]

        outliers[col] = {
            "method": "zscore",
            "lower_bound": np.nan,
            "upper_bound": np.nan,
            "threshold": threshold,
            "outlier_count": int(mask.sum()),
            "outlier_percent": float(mask.mean() * 100),
            "outlier_indices": values.index.tolist(),
            "outlier_values": values.tolist(),
        }

    return outliers


def detect_outliers(
    df: pd.DataFrame,
    method: str = "iqr",
    zscore_threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Detect outliers in numeric columns using the selected method.

    Args:
        df: Input dataframe.
        method: Outlier detection method, either 'iqr' or 'zscore'.
        zscore_threshold: Absolute z-score threshold used when method='zscore'.

    Returns:
        A pandas DataFrame with outlier information for each numeric column.
    """
    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        return pd.DataFrame(
            columns=[
                "column",
                "method",
                "lower_bound",
                "upper_bound",
                "threshold",
                "outlier_count",
                "outlier_percent",
                "outlier_indices",
                "outlier_values",
            ]
        )

    if method == "iqr":
        outliers = _detect_outliers_iqr(numeric_df)
    elif method == "zscore":
        outliers = _detect_outliers_zscore(
            numeric_df,
            threshold=zscore_threshold,
        )
    else:
        raise ValueError("method must be either 'iqr' or 'zscore'")

    outliers_df = (
        pd.DataFrame.from_dict(outliers, orient="index")
        .reset_index()
        .rename(columns={"index": "column"})
        .sort_values(by="outlier_count", ascending=False)
        .reset_index(drop=True)
    )

    return outliers_df


def print_outlier_summary(outliers_df: pd.DataFrame) -> None:
    """
    Print a readable summary of outlier detection results.

    Args:
        outliers_df: Output dataframe returned by detect_outliers().
    """
    if outliers_df.empty:
        print("No numeric columns were found for outlier detection.")
        return

    total_columns = len(outliers_df)
    columns_with_outliers = (outliers_df["outlier_count"] > 0).sum()
    total_outliers = int(outliers_df["outlier_count"].sum())

    print("\nOutlier detection summary")
    print("-" * 30)
    print(f"Method used: {outliers_df['method'].iloc[0]}")
    print(f"Numeric columns analyzed: {total_columns}")
    print(f"Columns with at least one outlier: {columns_with_outliers}")
    print(f"Total outlier observations across all numeric columns: {total_outliers}")

    non_zero_outliers = outliers_df[outliers_df["outlier_count"] > 0].copy()

    if non_zero_outliers.empty:
        print("\nNo outliers were detected in any numeric column.")
        return

    print("\nTop columns by outlier count:")
    print(
        non_zero_outliers[["column", "outlier_count", "outlier_percent"]]
        .sort_values("outlier_count", ascending=False)
        .head(10)
        .to_string(index=False)
    )

    max_row = non_zero_outliers.sort_values("outlier_count", ascending=False).iloc[0]
    print(
        f"\nColumn with the most outliers: {max_row['column']} "
        f"({max_row['outlier_count']} outliers, {max_row['outlier_percent']:.2f}%)"
    )


if __name__ == "__main__":
    # 1. Load and survey the data
    df = load_data()

    print("First 5 rows:")
    print(df.head())

    print("\nFirst 2 rows (transposed view for easier inspection of wide tables):")
    print(df.head(2).T)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types and non-null counts:")
    df.info()

    print("\nDescriptive statistics:")
    print(df.describe(include="all"))

    print("\nMissing values per column:")
    missing_summary = summarize_missing_values(df)
    if missing_summary.empty:
        print("The dataset has no missing values.")
    else:
        print(missing_summary)

    # 2. Missing-value check: no missing values were found, so no imputation or row removal was needed.

    # 3. Outliers detection
    outliers_iqr_df = detect_outliers(df, method="iqr")
    outliers_zscore_df = detect_outliers(df, method="zscore", zscore_threshold=3.0)

    print_outlier_summary(outliers_iqr_df)
    print_outlier_summary(outliers_zscore_df)

    """
    The IQR-based method detected substantially more outliers than the Z-score method 
    (798 vs. 110 observations), suggesting that several numeric features are skewed and 
    not well approximated by a normal distribution. This is expected in HR tabular data, 
    where variables such as training frequency, years since promotion, stock option level, 
    and number of previous companies are often discrete and unevenly distributed.

    Because Z-score relies on the mean and standard deviation and is more suitable for 
    approximately normal variables, IQR appears to be the more robust method for exploratory 
    outlier detection in this dataset. At the same time, many detected outliers may reflect 
    legitimate employee profiles rather than data errors, so they should be interpreted 
    cautiously and not removed automatically.
    
    * outliers were detected
    * but they were not automatically removed
    * for tree-based models, they are often less problematic
    * for linear or distance-based models, we may later consider scaling or winsorization, 
      but only if justified
    """

    # 4. Target variable distribution analysis
    attrition_counts = df["Attrition"].str.strip().str.lower().value_counts()

    yes_count = attrition_counts.get("yes", 0)
    no_count = attrition_counts.get("no", 0)

    attrition_rate = yes_count / (yes_count + no_count)
    print(f"\nAttrition rate: {attrition_rate}")

    """
    The target variable shows a moderate class imbalance, with an attrition rate of about 16%. 
    Therefore, ROC-AUC is an appropriate evaluation metric, but it should be complemented with 
    additional metrics such as PR-AUC, precision, recall, and F1-score to better assess performance 
    on the minority class.
    """

    # 5. EDA Visualization
    attrition_yes = df[df["Attrition"].str.strip().str.lower() == "yes"]
    attrition_no = df[df["Attrition"].str.strip().str.lower() == "no"]

    # a. Age-Attrition
    df.boxplot(column="Age", by="Attrition", grid=False)
    plt.title("Age Distribution by Attrition")
    plt.suptitle("")
    plt.xlabel("Attrition")
    plt.ylabel("Age")
    plt.show()

    """
    The boxplot indicates that attrition is more common among younger employees. 
    Employees who left the company have a lower median age than those who stayed, 
    suggesting that younger workers may be at higher risk of churn.
    """

    # b. Correlation Between Salary and Attrition
    df.boxplot(column="MonthlyIncome", by="Attrition", grid=False)

    plt.title("Monthly Income by Attrition")
    plt.suptitle("")
    plt.xlabel("Attrition")
    plt.ylabel("Monthly Income")
    plt.show()

    df_corr = df.copy()
    df_corr["AttritionBinary"] = df_corr["Attrition"].str.strip().str.lower().map({"no": 0, "yes": 1})

    corr_value = df_corr["MonthlyIncome"].corr(df_corr["AttritionBinary"])
    print("\nCorrelation between MonthlyIncome and AttritionBinary:", corr_value)

    """
    Employees who left the company tend to have lower monthly income than those who stayed. 
    The median income, the interquartile range, and the upper non-outlier range are all lower 
    for the attrition group. This suggests a negative relationship between salary and attrition.
    In addition, the attrition group shows fewer and generally lower high-income outliers than
    the non-attrition group.
    """

    # c. Correlation heatmap

    df_corr = df.copy()
    df_corr["AttritionBinary"] = df_corr["Attrition"].str.strip().str.lower().map({"no": 0, "yes": 1})

    numeric_df = df_corr.select_dtypes(include="number")  # <-- Selects numeric columns only
    corr_matrix = numeric_df.corr()

    plt.figure(figsize=(12, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", square=True)

    plt.title("Correlation Heatmap of Numeric Features")
    plt.show()

    """
    The correlation heatmap shows that all correlations with attrition are relatively 
    weak, indicating that employee churn is not driven by a single numeric factor alone. 
    Still, attrition shows mild negative correlations with Age, MonthlyIncome, TotalWorkingYears, 
    YearsAtCompany, YearsInCurrentRole, and YearsWithCurrManager. 
    This suggests that younger, less experienced, and lower-paid employees may be at somewhat 
    higher risk of leaving the company.
    """

    # d. OverTime vs Attrition
    overtime_attrition_rate = (
            pd.crosstab(df["OverTime"], df["Attrition"], normalize="index") * 100
    )

    overtime_attrition_rate.plot(kind="bar", figsize=(8, 5))

    plt.title("Attrition Rate by OverTime")
    plt.xlabel("OverTime")
    plt.ylabel("Percentage")
    plt.legend(title="Attrition")
    plt.xticks(rotation=0)
    plt.show()

    """
    The chart shows a clear association between overtime and attrition. 
    Employees with overtime have a much higher attrition rate than employees without overtime, 
    which suggests that heavier workload or lower work-life balance may contribute to churn.
    """

    # c. Attrition Rate by Department

    department_attrition_rate = (
            pd.crosstab(df["Department"], df["Attrition"], normalize="index") * 100
    )

    ax = department_attrition_rate.plot(kind="bar", figsize=(9, 5))

    plt.title("Attrition Rate by Department")
    plt.xlabel("Department")
    plt.ylabel("Percentage")
    plt.legend(title="Attrition")
    plt.xticks(rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3)
    plt.show()

    """
    The attrition rate varies across departments. Sales shows the highest attrition rate, 
    followed by Human Resources, while Research & Development has the lowest attrition rate. 
    This suggests that employee churn risk may differ by department, possibly due to 
    differences in workload, job pressure, incentives, or career dynamics.
    """

    # Stats by Attrition
    numeric_cols = df.select_dtypes(include="number").columns

    attrition_stats = (
        df.groupby("Attrition")[numeric_cols]
        .agg(["mean", "median", "std"])
    )

    attrition_stats.columns = [
        f"{col}_{stat}" for col, stat in attrition_stats.columns
    ]

    attrition_stats = attrition_stats.reset_index()

    print(f"\nAttrition Stats:\n{attrition_stats.T}")

    """
    The grouped descriptive statistics show clear differences between employees who stayed and 
    employees who left. Employees with attrition are younger on average (33.6 vs. 37.6), 
    earn substantially less monthly income (4,787 vs. 6,833), have fewer total working years (8.2 vs. 11.9), 
    spend fewer years at the company (5.1 vs. 7.4), and have fewer years in their current role and with 
    their current manager. They also tend to have lower stock option levels. Overall, the statistics suggest 
    that employees who leave are generally younger, less experienced, less established in the organization, 
    and lower paid.
    """
    exit()