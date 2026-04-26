from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import pointbiserialr
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

from src.data_loader import load_data
from src.feature_engineering import (
    encode_ordinal_and_binary_features,
    create_engineered_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FEATURE_IMPORTANCE_DIR = REPORTS_DIR / "feature_importance"


def find_latest_artifact(model_name: str = "logistic") -> Path:
    """
    Find the latest saved model artifact for the requested model.
    """
    model_dir = MODELS_DIR / model_name
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")

    candidates = sorted(model_dir.glob(f"{model_name}_best_*.joblib"))
    if not candidates:
        raise FileNotFoundError(f"No saved artifacts found under: {model_dir}")

    return candidates[-1]


def load_artifact(path: Path | str) -> dict[str, Any]:
    """
    Load a saved training artifact.
    """
    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise TypeError("Loaded artifact is not a dictionary.")
    if "model" not in artifact:
        raise KeyError("Artifact does not contain a 'model' entry.")
    return artifact


def prepare_feature_data() -> tuple[pd.DataFrame, pd.Series]:
    """
    Recreate the feature table used in training.
    """
    df = load_data()
    df = encode_ordinal_and_binary_features(df)
    df = create_engineered_features(df)
    df["Attrition"] = df["Attrition"].map({"No": 0, "Yes": 1})

    X = df.drop(columns=["Attrition"])
    y = df["Attrition"]
    return X, y


def split_feature_data(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Reproduce the same 70/15/15 split used in training.
    """
    from sklearn.model_selection import train_test_split

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def get_split_by_name(
    split_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Select which split to use for explanation.
    """
    split_name = split_name.lower()

    if split_name == "train":
        return X_train, y_train
    if split_name == "validation":
        return X_val, y_val
    if split_name == "test":
        return X_test, y_test

    raise ValueError("split_name must be one of: 'train', 'validation', 'test'")


def extract_pipeline_parts(model_obj):
    """
    Extract the preprocessing step and final estimator from a fitted sklearn pipeline.

    Expected for the current winning model:
    - pipeline.named_steps["preprocessor"]
    - pipeline.named_steps["model"]
    """
    if not hasattr(model_obj, "named_steps"):
        raise TypeError(
            "Saved model is not a sklearn pipeline with named_steps. "
            "This helper currently expects the winning model to be a pipeline."
        )

    if "preprocessor" not in model_obj.named_steps or "model" not in model_obj.named_steps:
        raise KeyError(
            "Pipeline must contain both 'preprocessor' and 'model' steps."
        )

    preprocessor = model_obj.named_steps["preprocessor"]
    final_model = model_obj.named_steps["model"]
    return preprocessor, final_model


def transform_features(preprocessor, X_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw features into the exact matrix seen by the fitted model.
    """
    X_transformed = preprocessor.transform(X_raw)

    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()
    X_transformed_df = pd.DataFrame(
        X_transformed,
        columns=feature_names,
        index=X_raw.index,
    )
    return X_transformed_df


def save_dataframe(df: pd.DataFrame, path: Path) -> Path:
    """
    Save a dataframe as CSV.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def compute_point_biserial_correlations(
    X_raw: pd.DataFrame,
    y: pd.Series,
) -> pd.DataFrame:
    """
    Compute point-biserial correlation between numeric features and the binary target.
    """
    numeric_cols = X_raw.select_dtypes(include="number").columns.tolist()
    rows = []

    for col in numeric_cols:
        series = X_raw[col]

        if series.nunique(dropna=True) < 2:
            corr = np.nan
            pvalue = np.nan
        else:
            corr, pvalue = pointbiserialr(y, series)

        rows.append(
            {
                "feature": col,
                "point_biserial_corr": corr,
                "abs_point_biserial_corr": abs(corr) if pd.notna(corr) else np.nan,
                "pvalue": pvalue,
            }
        )

    result = pd.DataFrame(rows).sort_values(
        by="abs_point_biserial_corr",
        ascending=False,
        kind="stable",
    )
    return result


def compute_logistic_coefficients(
    final_model,
    transformed_feature_names: list[str] | np.ndarray,
) -> pd.DataFrame:
    """
    Extract logistic regression coefficients on the transformed feature space.
    """
    if not isinstance(final_model, LogisticRegression):
        raise TypeError(
            "The final estimator is not LogisticRegression, so coefficient-based "
            "importance is not available in this form."
        )

    coefs = final_model.coef_[0]
    df = pd.DataFrame(
        {
            "feature": transformed_feature_names,
            "coefficient": coefs,
            "abs_coefficient": np.abs(coefs),
        }
    ).sort_values(by="abs_coefficient", ascending=False, kind="stable")
    return df


def plot_logistic_coefficients(
    coef_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 20,
    show_plot: bool = False,
) -> Path:
    """
    Plot top logistic coefficients by absolute magnitude.
    """
    plot_df = coef_df.head(top_n).copy()
    plot_df = plot_df.iloc[::-1]

    plt.figure(figsize=(10, 8))
    plt.barh(plot_df["feature"], plot_df["coefficient"])
    plt.xlabel("Coefficient")
    plt.ylabel("Transformed Feature")
    plt.title(f"Top {top_n} Logistic Regression Coefficients")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return output_path


def compute_permutation_importance_df(
    fitted_model,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    scoring: str = "average_precision",
    n_repeats: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compute permutation importance on raw input features.
    """
    result = permutation_importance(
        estimator=fitted_model,
        X=X_eval,
        y=y_eval,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    df = pd.DataFrame(
        {
            "feature": X_eval.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values(by="importance_mean", ascending=False, kind="stable")

    return df


def plot_permutation_importance(
    permutation_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 20,
    show_plot: bool = False,
) -> Path:
    """
    Plot top permutation importance features.
    """
    plot_df = permutation_df.head(top_n).copy()
    plot_df = plot_df.iloc[::-1]

    plt.figure(figsize=(10, 8))
    plt.barh(plot_df["feature"], plot_df["importance_mean"], xerr=plot_df["importance_std"])
    plt.xlabel("Permutation Importance (mean score decrease)")
    plt.ylabel("Raw Feature")
    plt.title(f"Top {top_n} Permutation Importances")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return output_path


def _import_shap():
    """
    Local SHAP import with a clearer error if the package is missing.
    """
    try:
        import shap  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The 'shap' package is required for SHAP explanations. "
            "Install it with: pip install shap"
        ) from exc
    return shap


def compute_shap_values(
    final_model,
    X_transformed_df: pd.DataFrame,
    background_size: int = 200,
):
    """
    Compute SHAP values on the transformed feature matrix seen by the fitted model.

    Explanation:
    - The pipeline model was trained on preprocessed data, not on the raw dataframe.
    - Therefore SHAP should explain the final model using the transformed matrix.
    """
    shap = _import_shap()

    if len(X_transformed_df) > background_size:
        background = X_transformed_df.sample(background_size, random_state=42)
    else:
        background = X_transformed_df

    explainer = shap.Explainer(final_model, background)
    shap_values = explainer(X_transformed_df)
    return explainer, shap_values


def plot_shap_summary(
    shap_values,
    X_transformed_df: pd.DataFrame,
    output_path: Path,
    max_display: int = 20,
    show_plot: bool = False,
) -> Path:
    """
    Save a SHAP summary plot (global explanation).
    """
    shap = _import_shap()

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_transformed_df,
        max_display=max_display,
        show=False,
    )
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return output_path


def pick_risk_examples(
    fitted_model,
    X_eval_raw: pd.DataFrame,
) -> pd.DataFrame:
    """
    Pick three examples:
    - highest predicted risk
    - medium predicted risk
    - lowest predicted risk
    """
    probs = fitted_model.predict_proba(X_eval_raw)[:, 1]
    proba_series = pd.Series(probs, index=X_eval_raw.index, name="predicted_probability")

    high_idx = proba_series.idxmax()
    low_idx = proba_series.idxmin()

    median_probability = float(np.median(probs))
    mid_idx = (proba_series - median_probability).abs().idxmin()

    examples = pd.DataFrame(
        {
            "risk_group": ["high_risk", "mid_risk", "low_risk"],
            "row_index": [high_idx, mid_idx, low_idx],
            "predicted_probability": [
                float(proba_series.loc[high_idx]),
                float(proba_series.loc[mid_idx]),
                float(proba_series.loc[low_idx]),
            ],
        }
    )
    return examples


def plot_shap_waterfall_examples(
    shap_values,
    example_positions: dict[str, int],
    output_dir: Path,
    show_plot: bool = False,
    max_display: int = 15,
) -> list[Path]:
    """
    Save local SHAP waterfall plots for selected examples.
    """
    shap = _import_shap()

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for label, position in example_positions.items():
        plt.figure()
        shap.plots.waterfall(
            shap_values[position],
            max_display=max_display,
            show=False,
        )
        plt.tight_layout()

        output_path = output_dir / f"{label}_waterfall.png"
        plt.savefig(output_path, bbox_inches="tight")
        saved_paths.append(output_path)

        if show_plot:
            plt.show()
        else:
            plt.close()

    return saved_paths


def run_feature_importance_analysis(
    artifact_path: Path | str | None = None,
    explanation_split: str = "validation",
    save_plots: bool = True,
    show_plots: bool = False,
) -> dict[str, Any]:
    """
    Run the full feature importance analysis for the saved winning artifact.
    """
    if artifact_path is None:
        artifact_path = find_latest_artifact("logistic")

    artifact_path = Path(artifact_path)
    artifact = load_artifact(artifact_path)
    fitted_model = artifact["model"]

    X_raw, y = prepare_feature_data()
    X_train, y_train, X_val, y_val, X_test, y_test = split_feature_data(X_raw, y)
    X_eval_raw, y_eval = get_split_by_name(
        explanation_split,
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
    )

    output_dir = FEATURE_IMPORTANCE_DIR / artifact_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    # Point-biserial correlation on the full feature table.
    point_biserial_df = compute_point_biserial_correlations(X_raw, y)
    point_biserial_path = save_dataframe(
        point_biserial_df,
        output_dir / "point_biserial_correlations.csv",
    )

    # Permutation importance on the chosen evaluation split, using the fitted model directly.
    permutation_df = compute_permutation_importance_df(
        fitted_model=fitted_model,
        X_eval=X_eval_raw,
        y_eval=y_eval,
        scoring="average_precision",
        n_repeats=20,
        random_state=42,
    )
    permutation_csv_path = save_dataframe(
        permutation_df,
        output_dir / "permutation_importance.csv",
    )
    permutation_plot_path = plot_permutation_importance(
        permutation_df,
        output_path=output_dir / "permutation_importance.png",
        top_n=20,
        show_plot=show_plots if save_plots else show_plots,
    )

    # Pipeline-specific interpretation pieces.
    preprocessor, final_model = extract_pipeline_parts(fitted_model)
    X_eval_transformed_df = transform_features(preprocessor, X_eval_raw)

    # Logistic coefficients.
    coef_df = compute_logistic_coefficients(
        final_model=final_model,
        transformed_feature_names=X_eval_transformed_df.columns.tolist(),
    )
    coef_csv_path = save_dataframe(
        coef_df,
        output_dir / "logistic_coefficients.csv",
    )
    coef_plot_path = plot_logistic_coefficients(
        coef_df,
        output_path=output_dir / "logistic_coefficients.png",
        top_n=20,
        show_plot=show_plots if save_plots else show_plots,
    )

    # SHAP on transformed features.
    _, shap_values = compute_shap_values(
        final_model=final_model,
        X_transformed_df=X_eval_transformed_df,
        background_size=min(200, len(X_eval_transformed_df)),
    )

    shap_summary_path = output_dir / "shap_summary.png"
    if save_plots or show_plots:
        plot_shap_summary(
            shap_values=shap_values,
            X_transformed_df=X_eval_transformed_df,
            output_path=shap_summary_path,
            max_display=20,
            show_plot=show_plots,
        )

    # Pick 3 local examples: high-risk, mid-risk, low-risk.
    example_df = pick_risk_examples(
        fitted_model=fitted_model,
        X_eval_raw=X_eval_raw,
    )
    examples_csv_path = save_dataframe(
        example_df,
        output_dir / "shap_example_rows.csv",
    )

    # Map original row indices to positions within the evaluation slice.
    position_lookup = {idx: pos for pos, idx in enumerate(X_eval_raw.index)}
    example_positions = {
        row["risk_group"]: position_lookup[row["row_index"]]
        for _, row in example_df.iterrows()
    }

    waterfall_paths: list[Path] = []
    if save_plots or show_plots:
        waterfall_paths = plot_shap_waterfall_examples(
            shap_values=shap_values,
            example_positions=example_positions,
            output_dir=output_dir,
            show_plot=show_plots,
            max_display=15,
        )

    return {
        "artifact_path": str(artifact_path),
        "output_dir": str(output_dir),
        "point_biserial_csv": str(point_biserial_path),
        "permutation_importance_csv": str(permutation_csv_path),
        "permutation_importance_plot": str(permutation_plot_path),
        "logistic_coefficients_csv": str(coef_csv_path),
        "logistic_coefficients_plot": str(coef_plot_path),
        "shap_summary_plot": str(shap_summary_path),
        "shap_examples_csv": str(examples_csv_path),
        "waterfall_plots": [str(path) for path in waterfall_paths],
    }


if __name__ == "__main__":
    artifact_path = None  # None = use latest logistic artifact
    explanation_split = "validation"  # "train", "validation", "test"
    save_plots = True
    show_plots = False

    results = run_feature_importance_analysis(
        artifact_path=artifact_path,
        explanation_split=explanation_split,
        save_plots=save_plots,
        show_plots=show_plots,
    )

    print("Feature importance analysis completed.")
    for key, value in results.items():
        print(f"{key}: {value}")