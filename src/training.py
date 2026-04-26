from pathlib import Path
from datetime import datetime
from itertools import product

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from catboost import CatBoostClassifier

from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline

from src.data_loader import load_data
from src.feature_engineering import (
    encode_ordinal_and_binary_features,
    create_engineered_features,
)
from src.preprocessing import (
    build_scaled_preprocessor,
    build_unscaled_preprocessor,
)
from src.param_grids import get_param_grid
from src.learning_curves import (
    save_sklearn_learning_curve_data,
    save_catboost_learning_curve_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
LEARNING_CURVES_DIR = PROJECT_ROOT / "reports" / "learning_curves"


def prepare_data():
    """
    Load the dataset, create engineered features, encode the target,
    and split into train/validation/test with a 70/15/15 split.
    """
    df = load_data()
    df = encode_ordinal_and_binary_features(df)
    df = create_engineered_features(df)

    df["Attrition"] = df["Attrition"].map({"No": 0, "Yes": 1})

    X = df.drop(columns=["Attrition"])
    y = df["Attrition"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    return X_train, y_train, X_val, y_val, X_test, y_test


def get_resampler(imbalance_strategy: str):
    """
    Return a resampler object for imbalanced-learn pipelines.
    """
    if imbalance_strategy == "smote":
        return SMOTE(random_state=42)
    if imbalance_strategy == "adasyn":
        return ADASYN(random_state=42)
    raise ValueError(f"Unsupported resampling strategy: {imbalance_strategy}")


def build_estimator(
    model_name: str,
    X_train: pd.DataFrame,
    imbalance_strategy: str = "class_weight",
):
    """
    Build an estimator according to model type and imbalance handling strategy.

    imbalance_strategy:
        - "class_weight": use model-native class weighting where supported
        - "smote": use SMOTE inside training CV pipeline
        - "adasyn": use ADASYN inside training CV pipeline
    """
    if model_name == "catboost":
        return CatBoostClassifier(
            loss_function="Logloss",
            verbose=0,
            random_state=42,
            auto_class_weights="Balanced",
        )

    if model_name == "logistic":
        preprocessor = build_scaled_preprocessor(X_train)
        model = LogisticRegression(
            random_state=42,
            class_weight="balanced" if imbalance_strategy == "class_weight" else None,
            max_iter=1000,
        )

    elif model_name == "svm":
        preprocessor = build_scaled_preprocessor(X_train)
        model = SVC(
            probability=True,
            random_state=42,
            class_weight="balanced" if imbalance_strategy == "class_weight" else None,
        )

    elif model_name == "random_forest":
        preprocessor = build_unscaled_preprocessor(X_train)
        model = RandomForestClassifier(
            random_state=42,
            class_weight="balanced" if imbalance_strategy == "class_weight" else None,
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    if imbalance_strategy == "class_weight":
        return ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

    if imbalance_strategy in {"smote", "adasyn"}:
        resampler = get_resampler(imbalance_strategy)
        return ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("resampler", resampler),
                ("model", model),
            ]
        )

    raise ValueError(f"Unknown imbalance strategy: {imbalance_strategy}")


def get_scoring_metrics() -> dict:
    """
    Multi-metric scoring dictionary for GridSearchCV.
    """
    return {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }


def tune_sklearn_model(
    estimator,
    param_grid: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    refit_metric: str = "pr_auc",
):
    """
    Tune a sklearn/imbalanced-learn-compatible pipeline using GridSearchCV.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    grid = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring=get_scoring_metrics(),
        refit=refit_metric,
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )

    grid.fit(X_train, y_train)

    return {
        "best_estimator": grid.best_estimator_,
        "best_params": grid.best_params_,
        "best_score": grid.best_score_,
        "cv_results": pd.DataFrame(grid.cv_results_),
    }


def get_cat_feature_indices(X: pd.DataFrame) -> list[int]:
    """
    Return categorical feature indices for CatBoost native categorical handling.
    """
    categorical_cols = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    return [X.columns.get_loc(col) for col in categorical_cols]


def cross_validate_catboost(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cat_feature_indices: list[int],
    n_splits: int = 5,
    metric: str = "pr_auc",
):
    """
    Manual cross-validation for CatBoost with early stopping.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores = []

    for _, (tr_idx, fold_val_idx) in enumerate(cv.split(X_train, y_train), start=1):
        X_tr = X_train.iloc[tr_idx]
        X_fold_val = X_train.iloc[fold_val_idx]
        y_tr = y_train.iloc[tr_idx]
        y_fold_val = y_train.iloc[fold_val_idx]

        model.fit(
            X_tr,
            y_tr,
            cat_features=cat_feature_indices,
            eval_set=(X_fold_val, y_fold_val),
            early_stopping_rounds=50,
            use_best_model=True,
            verbose=False,
        )

        y_fold_val_proba = model.predict_proba(X_fold_val)[:, 1]

        if metric == "pr_auc":
            fold_score = average_precision_score(y_fold_val, y_fold_val_proba)
        elif metric == "roc_auc":
            fold_score = roc_auc_score(y_fold_val, y_fold_val_proba)
        else:
            raise ValueError(f"Unsupported CV metric for CatBoost: {metric}")

        cv_scores.append(fold_score)

    return {
        "cv_scores": cv_scores,
        "mean_cv_score": float(np.mean(cv_scores)),
    }


def tune_catboost(
    param_grid: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cat_feature_indices: list[int],
    n_splits: int = 5,
    metric: str = "pr_auc",
):
    """
    Manual hyperparameter tuning for CatBoost over a small parameter grid.
    """
    keys = list(param_grid.keys())
    values = list(param_grid.values())

    best_score = -1.0
    best_params = None
    best_scores = None

    for combination in product(*values):
        params = dict(zip(keys, combination))

        model = CatBoostClassifier(
            loss_function="Logloss",
            auto_class_weights="Balanced",
            random_state=42,
            verbose=False,
            **params,
        )

        result = cross_validate_catboost(
            model=model,
            X_train=X_train,
            y_train=y_train,
            cat_feature_indices=cat_feature_indices,
            n_splits=n_splits,
            metric=metric,
        )

        mean_score = result["mean_cv_score"]

        if mean_score > best_score:
            best_score = mean_score
            best_params = params
            best_scores = result["cv_scores"]

    return {
        "best_params": best_params,
        "best_score": best_score,
        "best_cv_scores": best_scores,
    }


def select_best_threshold(
    y_true: pd.Series,
    y_proba,
    metric: str = "f1",
    thresholds: np.ndarray | None = None,
) -> tuple[float, float]:
    """
    Choose the best classification threshold on validation probabilities.
    """
    if thresholds is None:
        thresholds = np.linspace(0.1, 0.9, 81)

    best_threshold = 0.5
    best_score = -1.0

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "recall":
            score = recall_score(y_true, y_pred, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_true, y_pred, zero_division=0)
        else:
            raise ValueError(f"Unsupported threshold metric: {metric}")

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return float(best_threshold), float(best_score)


def evaluate_predictions(
    y_true: pd.Series,
    y_proba,
    threshold: float = 0.5,
) -> dict:
    """
    Evaluate probabilistic predictions using both threshold-free and thresholded metrics.
    """
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(
            y_true, y_pred, zero_division=0
        ),
    }


def compare_candidate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    imbalance_strategy: str = "class_weight",
    param_grid_config: str = "baseline",
):
    """
    Tune all candidate models and return their best results.
    Learning-curve data is computed and saved for each model.
    """
    model_names = ["logistic", "svm", "random_forest", "catboost"]
    results = {}

    for model_name in model_names:
        print(f"\nTuning model: {model_name}")

        if model_name == "catboost":
            param_grid = get_param_grid(model_name, config_name=param_grid_config)
            cat_feature_indices = get_cat_feature_indices(X_train)

            result = tune_catboost(
                param_grid=param_grid,
                X_train=X_train,
                y_train=y_train,
                cat_feature_indices=cat_feature_indices,
                n_splits=5,
                metric="pr_auc",
            )

            best_estimator = CatBoostClassifier(
                loss_function="Logloss",
                auto_class_weights="Balanced",
                random_state=42,
                verbose=False,
                **result["best_params"],
            )

            learning_curve_data_path = save_catboost_learning_curve_data(
                best_params=result["best_params"],
                X=X_train,
                y=y_train,
                model_name=model_name,
                cat_feature_indices=cat_feature_indices,
                save_dir=LEARNING_CURVES_DIR,
                n_splits=5,
            )

            results[model_name] = {
                "imbalance_strategy": "catboost_auto_class_weights",
                "best_params": result["best_params"],
                "best_score": result["best_score"],
                "cv_scores": result["best_cv_scores"],
                "best_estimator": best_estimator,
                "learning_curve_data_path": str(learning_curve_data_path),
            }

        else:
            estimator = build_estimator(
                model_name=model_name,
                X_train=X_train,
                imbalance_strategy=imbalance_strategy,
            )
            param_grid = get_param_grid(model_name, config_name=param_grid_config)

            result = tune_sklearn_model(
                estimator=estimator,
                param_grid=param_grid,
                X_train=X_train,
                y_train=y_train,
                n_splits=5,
                refit_metric="pr_auc",
            )

            learning_curve_data_path = save_sklearn_learning_curve_data(
                estimator=result["best_estimator"],
                X=X_train,
                y=y_train,
                model_name=model_name,
                save_dir=LEARNING_CURVES_DIR,
                scoring="average_precision",
                n_splits=5,
            )

            results[model_name] = {
                "imbalance_strategy": imbalance_strategy,
                "best_params": result["best_params"],
                "best_score": result["best_score"],
                "cv_results": result["cv_results"],
                "best_estimator": result["best_estimator"],
                "learning_curve_data_path": str(learning_curve_data_path),
            }

    return results


def select_best_model(results: dict) -> tuple[str, dict]:
    """
    Select the winning model according to best CV score.
    """
    best_model_name = max(results, key=lambda name: results[name]["best_score"])
    return best_model_name, results[best_model_name]


def fit_and_validate_best_model(
    best_model_name: str,
    best_result: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    threshold_metric: str = "f1",
):
    """
    Fit the winning model on the training set, choose threshold on validation,
    and evaluate validation performance.
    """
    model = best_result["best_estimator"]

    if best_model_name == "catboost":
        cat_feature_indices = get_cat_feature_indices(X_train)
        model.fit(
            X_train,
            y_train,
            cat_features=cat_feature_indices,
            verbose=False,
        )
    else:
        model.fit(X_train, y_train)

    y_val_proba = model.predict_proba(X_val)[:, 1]

    best_threshold, best_threshold_score = select_best_threshold(
        y_true=y_val,
        y_proba=y_val_proba,
        metric=threshold_metric,
    )

    val_metrics = evaluate_predictions(
        y_true=y_val,
        y_proba=y_val_proba,
        threshold=best_threshold,
    )

    return model, best_threshold, best_threshold_score, val_metrics


def evaluate_on_test(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
):
    """
    Evaluate the final chosen model on the held-out test set.
    """
    y_test_proba = model.predict_proba(X_test)[:, 1]

    return evaluate_predictions(
        y_true=y_test,
        y_proba=y_test_proba,
        threshold=threshold,
    )


def save_model(artifact: dict, model_name: str, save_dir: Path) -> Path:
    """
    Save the fitted model artifact with simple timestamp-based versioning.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = save_dir / f"{model_name}_{timestamp}.joblib"
    joblib.dump(artifact, save_path)
    return save_path


if __name__ == "__main__":
    imbalance_strategy = "adasyn"  # "class_weight", "smote", "adasyn"
    param_grid_config = "baseline"  # "baseline", "wider", "light"

    X_train, y_train, X_val, y_val, X_test, y_test = prepare_data()

    results = compare_candidate_models(
        X_train=X_train,
        y_train=y_train,
        imbalance_strategy=imbalance_strategy,
        param_grid_config=param_grid_config,
    )
    best_model_name, best_result = select_best_model(results)

    print(f"\nBest model: {best_model_name}")
    print(f"Imbalance strategy: {best_result['imbalance_strategy']}")
    print(f"Best CV score: {best_result['best_score']:.4f}")
    print(f"Best params: {best_result['best_params']}")
    print(f"Learning curve data saved to: {best_result['learning_curve_data_path']}")

    best_model, best_threshold, threshold_score, val_metrics = fit_and_validate_best_model(
        best_model_name=best_model_name,
        best_result=best_result,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        threshold_metric="f1",
    )

    print(f"\nBest threshold on validation: {best_threshold:.3f}")
    print(f"Validation threshold score: {threshold_score:.4f}")
    print("\nValidation metrics:")
    for key, value in val_metrics.items():
        print(f"{key}:")
        print(value)

    test_metrics = evaluate_on_test(
        model=best_model,
        X_test=X_test,
        y_test=y_test,
        threshold=best_threshold,
    )

    print("\nTest metrics:")
    for key, value in test_metrics.items():
        print(f"{key}:")
        print(value)

    artifact = {
        "model": best_model,
        "threshold": best_threshold,
        "model_name": best_model_name,
        "best_params": best_result["best_params"],
        "best_cv_score": best_result["best_score"],
        "imbalance_strategy": best_result["imbalance_strategy"],
        "param_grid_config": param_grid_config,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "learning_curve_data_path": best_result["learning_curve_data_path"],
    }

    save_path = save_model(
        artifact=artifact,
        model_name=f"{best_model_name}_best",
        save_dir=MODELS_DIR / best_model_name,
    )
    print(f"\nSaved best model to: {save_path}")