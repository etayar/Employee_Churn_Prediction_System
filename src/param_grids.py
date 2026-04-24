PARAM_GRID_CONFIGS = {
    "baseline": {
        "logistic": {
            "model__C": [0.01, 0.1, 1, 10],
        },
        "svm": {
            "model__C": [0.1, 1, 10],
            "model__kernel": ["linear", "rbf"],
        },
        "random_forest": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 5, 10],
        },
        "catboost": {
            "depth": [4, 6, 8],
            "learning_rate": [0.03, 0.05, 0.1],
            "iterations": [200, 400],
        },
    },
    "wider": {
        "logistic": {
            "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
        },
        "svm": {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__kernel": ["linear", "rbf"],
            "model__gamma": ["scale", "auto"],
        },
        "random_forest": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [None, 5, 10, 15],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        },
        "catboost": {
            "depth": [4, 6, 8, 10],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "iterations": [200, 400, 800],
            "l2_leaf_reg": [1, 3, 5, 7],
        },
    },
    "light": {
        "logistic": {
            "model__C": [0.01, 0.1, 1],
        },
        "svm": {
            "model__C": [0.1, 1],
            "model__kernel": ["linear", "rbf"],
        },
        "random_forest": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [5, 10],
        },
        "catboost": {
            "depth": [4, 6],
            "learning_rate": [0.03, 0.05],
            "iterations": [200, 400],
        },
    },
}


def get_param_grid(model_name: str, config_name: str = "baseline") -> dict:
    if config_name not in PARAM_GRID_CONFIGS:
        raise ValueError(f"Unknown param grid config: {config_name}")

    config = PARAM_GRID_CONFIGS[config_name]

    if model_name not in config:
        raise ValueError(f"Unknown model name: {model_name}")

    return config[model_name]