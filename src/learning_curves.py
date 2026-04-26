from pathlib import Path
from datetime import datetime
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.metrics import average_precision_score
from catboost import CatBoostClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEARNING_CURVES_DIR = PROJECT_ROOT / "reports" / "learning_curves"


def save_sklearn_learning_curve_data(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    save_dir: Path,
    scoring: str = "average_precision",
    n_splits: int = 5,
) -> Path:
    """
    Compute and save learning-curve data for a sklearn/imbalanced-learn estimator.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    train_sizes, train_scores, val_scores = learning_curve(
        estimator=estimator,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        train_sizes=np.linspace(0.1, 1.0, 5),
        n_jobs=-1,
        shuffle=True,
        random_state=42,
    )

    artifact = {
        "model_name": model_name,
        "scoring": scoring,
        "train_sizes": train_sizes,
        "train_scores": train_scores,
        "val_scores": val_scores,
        "train_mean": train_scores.mean(axis=1),
        "train_std": train_scores.std(axis=1),
        "val_mean": val_scores.mean(axis=1),
        "val_std": val_scores.std(axis=1),
    }

    save_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = save_dir / f"{model_name}_learning_curve_data_{timestamp}.joblib"
    joblib.dump(artifact, save_path)
    return save_path


def save_catboost_learning_curve_data(
    best_params: dict,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    cat_feature_indices: list[int],
    save_dir: Path,
    n_splits: int = 5,
) -> Path:
    """
    Compute and save learning-curve data for CatBoost manually.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    train_size_fractions = np.linspace(0.2, 1.0, 5)

    absolute_train_sizes = []
    train_means = []
    train_stds = []
    val_means = []
    val_stds = []

    for frac in train_size_fractions:
        fold_train_scores = []
        fold_val_scores = []

        for tr_idx, val_idx in cv.split(X, y):
            X_full_tr = X.iloc[tr_idx]
            y_full_tr = y.iloc[tr_idx]
            X_fold_val = X.iloc[val_idx]
            y_fold_val = y.iloc[val_idx]

            subset_size = max(10, int(len(X_full_tr) * frac))
            X_tr = X_full_tr.iloc[:subset_size]
            y_tr = y_full_tr.iloc[:subset_size]

            model = CatBoostClassifier(
                loss_function="Logloss",
                auto_class_weights="Balanced",
                random_state=42,
                verbose=False,
                **best_params,
            )

            model.fit(
                X_tr,
                y_tr,
                cat_features=cat_feature_indices,
                eval_set=(X_fold_val, y_fold_val),
                early_stopping_rounds=50,
                use_best_model=True,
                verbose=False,
            )

            y_tr_proba = model.predict_proba(X_tr)[:, 1]
            y_val_proba = model.predict_proba(X_fold_val)[:, 1]

            fold_train_scores.append(average_precision_score(y_tr, y_tr_proba))
            fold_val_scores.append(average_precision_score(y_fold_val, y_val_proba))

        absolute_train_sizes.append(subset_size)
        train_means.append(float(np.mean(fold_train_scores)))
        train_stds.append(float(np.std(fold_train_scores)))
        val_means.append(float(np.mean(fold_val_scores)))
        val_stds.append(float(np.std(fold_val_scores)))

    artifact = {
        "model_name": model_name,
        "scoring": "average_precision",
        "train_sizes": np.array(absolute_train_sizes),
        "train_mean": np.array(train_means),
        "train_std": np.array(train_stds),
        "val_mean": np.array(val_means),
        "val_std": np.array(val_stds),
    }

    save_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = save_dir / f"{model_name}_learning_curve_data_{timestamp}.joblib"
    joblib.dump(artifact, save_path)
    return save_path


def load_learning_curve_data(path: Path | str) -> dict:
    """
    Load saved learning-curve data artifact.
    """
    return joblib.load(path)


def plot_learning_curve(
    curve_data: dict,
    save_path: Path | str | None = None,
    show: bool = True,
    save: bool = False,
) -> None:
    """
    Plot learning curve from saved artifact data.
    """
    train_sizes = np.array(curve_data["train_sizes"])
    train_mean = np.array(curve_data["train_mean"])
    val_mean = np.array(curve_data["val_mean"])
    train_std = np.array(curve_data.get("train_std", np.zeros_like(train_mean)))
    val_std = np.array(curve_data.get("val_std", np.zeros_like(val_mean)))

    metric_label = curve_data.get("scoring", "score")
    if metric_label == "average_precision":
        metric_label = "PR-AUC"

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mean, marker="o", label="Train")
    plt.plot(train_sizes, val_mean, marker="o", label="Validation")

    plt.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.2,
    )
    plt.fill_between(
        train_sizes,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.2,
    )

    plt.title(f"Learning Curve - {curve_data['model_name']}")
    plt.xlabel("Training Set Size")
    plt.ylabel(metric_label)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save:
        if save_path is None:
            raise ValueError("save_path must be provided when save=True")
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    input_path = LEARNING_CURVES_DIR / "logistic_learning_curve_data_20260424_143803.joblib"
    show_plot = True
    save_plot = True

    curve_data = load_learning_curve_data(input_path)

    output_path = input_path.with_suffix(".png") if save_plot else None

    plot_learning_curve(
        curve_data=curve_data,
        save_path=output_path,
        show=show_plot,
        save=save_plot,
    )

    print(f"Loaded learning-curve data from: {input_path}")
    if save_plot:
        print(f"Saved plot to: {output_path}")