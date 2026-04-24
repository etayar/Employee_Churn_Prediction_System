import pandas as pd
from data_loader import load_data


def encode_ordinal_and_binary_features(df: pd.DataFrame) -> pd.DataFrame:
    """Map selected ordinal and binary categorical features to numeric values."""
    df = df.copy()

    business_travel_map = {
        "Non-Travel": 0,
        "Travel_Rarely": 1,
        "Travel_Frequently": 2,
    }
    satisfaction_map = {
        "Low": 1,
        "Medium": 2,
        "High": 3,
        "Very High": 4,
    }
    job_level_map = {
        "Entry Level": 1,
        "Junior Level": 2,
        "Mid Level": 3,
        "Senior Level": 4,
        "Executive Level": 5,
    }
    overtime_map = {"No": 0, "Yes": 1}
    performance_rating_map = {"Excellent": 1, "Outstanding": 2}
    work_life_balance_map = {
        "Bad": 1,
        "Good": 2,
        "Better": 3,
        "Best": 4,
    }

    df["BusinessTravel_Ordinal"] = df["BusinessTravel"].map(business_travel_map)
    df["EnvironmentSatisfaction_Ordinal"] = df["EnvironmentSatisfaction"].map(satisfaction_map)
    df["JobInvolvement_Ordinal"] = df["JobInvolvement"].map(satisfaction_map)
    df["JobSatisfaction_Ordinal"] = df["JobSatisfaction"].map(satisfaction_map)
    df["RelationshipSatisfaction_Ordinal"] = df["RelationshipSatisfaction"].map(satisfaction_map)
    df["JobLevel_Ordinal"] = df["JobLevel"].map(job_level_map)
    df["PerformanceRating_Ordinal"] = df["PerformanceRating"].map(performance_rating_map)
    df["WorkLifeBalance_Ordinal"] = df["WorkLifeBalance"].map(work_life_balance_map)
    df["OverTime_Binary"] = df["OverTime"].map(overtime_map)

    return df


def show_unique_values(df: pd.DataFrame, cols: list[str]) -> None:
    """Print unique values for selected columns."""
    for col in cols:
        print(f"\n{col}:")
        print(sorted(df[col].dropna().unique()))


def create_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create candidate engineered features for churn modeling.

    The engineered features are derived only from predictor variables and do not use
    the target variable `Attrition`. Therefore, they do not introduce direct target leakage.
    In addition, they are based on employee attributes that would reasonably be available
    at prediction time.
    """
    df = df.copy()

    # This feature flags married employees who work overtime, under the hypothesis that
    # overtime may create greater work-life strain for employees with family responsibilities.
    df["Married_And_OverTime"] = (
        (df["MaritalStatus"] == "Married") & (df["OverTime"] == "Yes")
    ).astype(int)

    # This feature captures whether compensation is aligned with job seniority/responsibility.
    df["income_to_joblevel"] = (
        df["MonthlyIncome"] / df["JobLevel_Ordinal"]
    )

    # This feature captures internal progression within the current company while adjusting
    # for total career experience.
    df["internal_progression"] = (
        df["JobLevel_Ordinal"] * df["YearsAtCompany"] / (df["TotalWorkingYears"] + 1)
    )

    # This feature captures company tenure relative to stock option level.
    df["tenure_to_stockoption"] = (
        df["YearsAtCompany"] / (df["StockOptionLevel"] + 1)
    )

    # This feature captures commute burden relative to compensation, accumulated over time
    # in the company.
    df["commute_tenure_to_income"] = (
        df["DistanceFromHome"] * df["YearsAtCompany"] / (df["MonthlyIncome"])
    )

    return df


if __name__ == "__main__":
    df = load_data()

    # Before feature engineering, I distinguished between ordinal categorical variables and nominal categorical
    # variables. Ordinal features such as JobLevel, JobSatisfaction, and WorkLifeBalance have a meaningful
    # order and can be used numerically. In contrast, nominal features such as Department, JobRole, and Gender
    # do not have a natural ranking, so arbitrary integer mapping would introduce artificial order. Therefore,
    # only features with meaningful numeric or ordinal interpretation were used in mathematical feature
    # engineering, while nominal variables were reserved for later encoding during the modeling stage.

    cols = [
        "BusinessTravel",
        "EnvironmentSatisfaction",
        "JobInvolvement",
        "JobLevel",
        "JobSatisfaction",
        "OverTime",
        "PerformanceRating",
        "RelationshipSatisfaction",
        "WorkLifeBalance",
    ]

    show_unique_values(df, cols)

    # Based on the unique category values, I created the
    # `encode_ordinal_and_binary_features` function to map ordinal and binary
    # categorical features into numeric representations so they can be used in
    # mathematical feature engineering.

    df = encode_ordinal_and_binary_features(df)
    df = create_engineered_features(df)

    print("\nEngineered feature preview:")
    print(
        df[
            [
                "Married_And_OverTime",
                "income_to_joblevel",
                "internal_progression",
                "tenure_to_stockoption",
                "commute_tenure_to_income",
            ]
        ].head()
    )

    exit()