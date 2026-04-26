import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_scaled_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    if "Attrition" in df.columns:
        df = df.drop(columns=["Attrition"])

    numeric_cols = df.select_dtypes(include="number").columns
    categorical_cols = df.select_dtypes(include=["object", "category", "string"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return preprocessor


def build_unscaled_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    if "Attrition" in df.columns:
        df = df.drop(columns=["Attrition"])

    numeric_cols = df.select_dtypes(include="number").columns
    categorical_cols = df.select_dtypes(include=["object", "category", "string"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return preprocessor


def build_pipeline(preprocessor: ColumnTransformer, model) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

# MinMaxScaler is useful for models that are highly sensitive to feature ranges,
# such as neural networks and KNN, because it rescales all features into a bounded interval.
# However, since the selected models in this assignment are Logistic Regression, SVM, and
# tree-based models, StandardScaler was used for the linear/distance-based models, while tree-based
# models were left unscaled.


# Tree-based models generally do not require feature scaling, because they split each feature
# independently according to threshold values rather than relying on distances or global feature
# magnitudes. In addition, CatBoost can handle categorical variables natively, which reduces the
# need for explicit one-hot encoding compared with linear or distance-based models.


# Scaling before splitting is problematic because the scaling parameters are estimated using the full
# dataset, including validation/test data. This causes data leakage and can make performance estimates
# unrealistically optimistic (better performance as a result of data leakage). The correct procedure is to fit the scaler only on the training data and
# then transform the validation/test data with the same fitted scaler.