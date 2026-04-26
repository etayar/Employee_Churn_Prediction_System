## Productionization Plan

### A. Architecture

Since the final selected model is a structured-tabular attrition model, the most suitable production design 
is a **batch scoring service** with an optional **REST API** layer.

#### Serving layer
A practical architecture would be:
- **Batch daily job** for regular employee-risk scoring
- optional **REST API** for on-demand scoring of a single employee or small employee set

This is preferable to streaming because attrition prediction is not usually a millisecond real-time use case.
In most organizations, employee data is updated periodically through HR systems, so daily or scheduled batch inference is sufficient and simpler to maintain.

#### Framework
I would use:
- **FastAPI** for the serving API
- **Python + joblib** for loading the trained artifact
- **Docker** for packaging
- **cron / Airflow / Prefect** for scheduled batch inference

Why:
- **FastAPI** is lightweight, easy to document, and well suited for ML inference services
- **joblib** fits the current sklearn-based artifact format
- **Docker** makes deployment reproducible
- a workflow orchestrator is useful for recurring batch scoring and retraining jobs

#### Model versioning
Model versioning should include:
- trained model artifact (`.joblib`)
- threshold
- selected hyperparameters
- preprocessing configuration
- experiment metadata (imbalance strategy, param grid config, validation/test metrics)
- training timestamp / version id

A model registry can be implemented simply with:
- versioned artifact files in storage
- or a dedicated registry such as **MLflow Model Registry**

Each production model should have:
- a unique version
- a status (`staging`, `production`, `archived`)
- traceable evaluation metrics

---

### B. Data Pipeline

#### How new data flows to the model
The most practical setup is **daily batch ingestion** from HR systems.

Flow:
1. new employee records are extracted from the HR database / HRIS
2. raw data is validated
3. the same preprocessing and feature-engineering pipeline is applied
4. the model outputs attrition probabilities
5. scores are stored in a reporting table or dashboard for HR review

For this use case, **daily batch scoring** is more appropriate than real-time streaming.

#### Handling unseen features / categories
There are two cases:

1. **New columns not seen in training**
   - these should be rejected or ignored explicitly through schema validation
   - production input should match a fixed expected schema

2. **New categorical values not seen in training**
   - the preprocessing pipeline already uses `OneHotEncoder(handle_unknown="ignore")`
   - therefore unseen categories will not crash the system
   - they will simply be ignored in the encoded output

In production, schema validation should still flag unexpected categories for monitoring purposes.

#### Preprocessing pipeline
The preprocessing step should not be rebuilt manually in production.
Instead, the saved artifact should include the full fitted pipeline:
- preprocessing
- model
- threshold
- metadata

This artifact is loaded directly with `joblib`, so the exact same transformations used during
training are reused during inference.

That guarantees consistency between:
- training
- validation
- production inference

---

### C. Monitoring

### Data drift detection
Data drift means that the distribution of incoming production data is changing relative to the training data.

I would monitor:
- feature means / medians
- category frequency shifts
- missing-value rates
- key feature distributions such as:
  - `OverTime`
  - `BusinessTravel`
  - `JobSatisfaction`
  - `MonthlyIncome`
  - `DistanceFromHome`

Possible methods:
- PSI (Population Stability Index)
- KS test for numeric features
- simple dashboard-based distribution comparison

A strong shift in important features should trigger investigation.

### Model performance monitoring
Once ground-truth attrition outcomes become available, I would monitor:
- Precision
- Recall
- F1-score
- PR-AUC
- ROC-AUC
- confusion matrix trends

Because this is an imbalanced attrition problem, **PR-AUC**, **Recall**, and **F1** are especially important.

In addition, I would monitor:
- average predicted attrition probability
- percentage of employees flagged high-risk
- threshold-trigger rate over time

These operational metrics can reveal problems even before true labels fully accumulate.

### Alerting
Automatic alerts should be triggered when one or more of the following occurs:
- strong feature drift in top important variables
- significant drop in PR-AUC / Recall / F1 relative to the production baseline
- sudden rise in false positives or false negatives
- abnormal change in predicted high-risk rate

For example:
- PR-AUC drops by more than a predefined tolerance
- Recall drops below a business threshold
- PSI exceeds a drift threshold on several important features

---

### D. Retraining Strategy

#### Scheduled vs triggered retraining
I would use a **hybrid strategy**:
- **scheduled retraining** every fixed period, for example monthly or quarterly
- **triggered retraining** when drift or performance degradation is detected or when a critical 
  mass of data have accumulated (predefined threshold). This is based on the assumption that a 
  sufficiently large accumulation of new data may reflect changes in the underlying data distribution
  and therefore justify re-evaluation or retraining.

Why:
- scheduled retraining ensures the model stays reasonably fresh
- triggered retraining handles unexpected changes in workforce patterns

#### How much new data is needed
Retraining should not happen for tiny updates.
A meaningful retraining cycle should require:
- a sufficient number of new labeled employee outcomes
- enough new attrition events to meaningfully update the minority class signal

In practice, I would define a minimum threshold such as:
- a certain percentage increase in labeled data
- or a minimum number of new positive attrition cases

Since attrition is imbalanced, the number of **new positive cases** matters more than just the raw number
of new rows.

#### How to verify the new model is better
Before deployment, the new model should be compared against the current production model on a held-out 
evaluation set or a recent backtesting window.

The new model should be promoted only if it is at least as good, and preferably better, on the main
business metrics:
- PR-AUC
- Recall
- F1-score
- the false-positive / false-negative tradeoff in the confusion matrix at the chosen threshold

The same threshold-selection procedure should also be repeated.

A safe deployment flow would be:
1. train candidate model
2. evaluate against current production model
3. approve only if performance is improved or at least not degraded on the main business metrics
4. deploy first to **staging**
5. then promote to **production**

---

## Final Production Recommendation

For this attrition project, the best production design is a **daily batch scoring pipeline** backed by
a **versioned sklearn artifact**, with optional **FastAPI** serving for ad hoc predictions. The system 
should include strict schema validation, reuse the saved preprocessing pipeline exactly, monitor both 
feature drift and delayed-label performance, and retrain using a hybrid scheduled + triggered strategy.
This design is realistic, maintainable, and aligned with the business nature of employee attrition prediction.