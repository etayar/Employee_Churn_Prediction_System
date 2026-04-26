## Model Comparison Summary

### Baseline Search Configuration
In the baseline hyperparameter search, the best-performing model was **Logistic Regression** 
with **class balancing** and regularization strength **C = 0.01**. The best cross-validation 
score was **0.6863**.

The final classification threshold was selected on the validation set by maximizing the F1-score.
A threshold above 0.5 was preferred (**0.61**) because it reduced false positive predictions while preserving 
a reasonable recall level. This reflects a practical tradeoff between identifying employees at risk of
attrition and avoiding too many unnecessary alerts.

#### Validation Performance
- Accuracy: **0.8818**
- Precision: **0.6452**
- Recall: **0.5714**
- F1-score: **0.6061**
- ROC-AUC: **0.8107**
- PR-AUC: **0.6442**

#### Test Performance
- Accuracy: **0.8462**
- Precision: **0.5238**
- Recall: **0.6111**
- F1-score: **0.5641**
- ROC-AUC: **0.8486**
- PR-AUC: **0.6554**

#### Conclusion
The baseline experiment showed that a relatively simple, strongly regularized Logistic Regression
model generalized well on this structured HR dataset. Although more complex models were evaluated, 
the linear model achieved the best overall balance between discrimination and generalization.

---

### Wider Search Configuration
To verify that the previous result was not caused by a limited hyperparameter search, I repeated the 
experiment using a **wider parameter grid**. The outcome remained unchanged: **Logistic Regression** was
still the best model, with the same best hyperparameter **C = 0.01**, the same threshold **0.61**, and the 
same validation and test performance.

#### Conclusion
The wider search strengthened the conclusion that Logistic Regression did not win by chance due to a 
narrow search space. Under the current preprocessing, feature engineering, imbalance handling, and 
evaluation setup, the simpler regularized linear model consistently outperformed the more complex alternatives.

---

### Overall Interpretation
Across both search configurations, Logistic Regression remained the most robust model. This suggests that 
the attrition signal in the dataset is captured well by a relatively simple decision boundary, especially 
after the preprocessing and feature engineering steps. The final model achieved good ranking
performance (**ROC-AUC ≈ 0.85**, **PR-AUC ≈ 0.66**) and was able to identify a meaningful portion of 
employees at risk of churn (**Recall ≈ 0.61**) while maintaining moderate precision (**≈ 0.52**).

This makes the model practically useful as a screening tool for HR, especially when the goal is to 
identify employees at elevated attrition risk for further review or intervention.

---

## Imbalance Strategy Comparison (Baseline Grid)

After identifying Logistic Regression as the strongest model family, I compared three imbalance-handling
strategies under the same **baseline** parameter grid:

- `class_weight`
- `SMOTE`
- `ADASYN`

In all three cases, the best-performing model remained **Logistic Regression** with **C = 0.01**, 
which suggests that the model choice itself is stable across imbalance-handling methods.

### 1. Class Weight
**Best model:** Logistic Regression  
**Best params:** `C = 0.01`  
**Best CV score:** `0.6863`

#### Validation
- Accuracy: **0.8818**
- Precision: **0.6452**
- Recall: **0.5714**
- F1-score: **0.6061**
- ROC-AUC: **0.8107**
- PR-AUC: **0.6442**

#### Test
- Accuracy: **0.8462**
- Precision: **0.5238**
- Recall: **0.6111**
- F1-score: **0.5641**
- ROC-AUC: **0.8486**
- PR-AUC: **0.6554**

**Interpretation:**  
This was the strongest overall strategy according to the selected tuning criterion. It achieved the
best cross-validation score and the best validation PR-AUC, while maintaining a reasonable balance 
between recall and precision.

---

### 2. SMOTE
**Best model:** Logistic Regression  
**Best params:** `C = 0.01`  
**Best CV score:** `0.6717`

#### Validation
- Accuracy: **0.8500**
- Precision: **0.5263**
- Recall: **0.5714**
- F1-score: **0.5479**
- ROC-AUC: **0.7932**
- PR-AUC: **0.5844**

#### Test
- Accuracy: **0.8416**
- Precision: **0.5106**
- Recall: **0.6667**
- F1-score: **0.5783**
- ROC-AUC: **0.8417**
- PR-AUC: **0.6436**

**Interpretation:**  
SMOTE produced a more recall-oriented model. It identified a larger share of employees who left, 
but at the cost of more false positives and lower PR-AUC. Compared with `class_weight`, it was weaker
on the main tuning metric but slightly better on test recall and test F1.

---

### 3. ADASYN
**Best model:** Logistic Regression  
**Best params:** `C = 0.01`  
**Best CV score:** `0.6787`

#### Validation
- Accuracy: **0.8500**
- Precision: **0.5250**
- Recall: **0.6000**
- F1-score: **0.5600**
- ROC-AUC: **0.8017**
- PR-AUC: **0.5997**

#### Test
- Accuracy: **0.8416**
- Precision: **0.5111**
- Recall: **0.6389**
- F1-score: **0.5679**
- ROC-AUC: **0.8479**
- PR-AUC: **0.6466**

**Interpretation:**  
ADASYN also pushed the model toward better minority-class recall, but with lower precision and weaker 
PR-AUC than `class_weight`. Compared with SMOTE, ADASYN was slightly more balanced and performed somewhat
better on validation.

---

## Overall Conclusion on Imbalance Handling

The model family and hyperparameter choice were stable across all three imbalance 
strategies: **Logistic Regression with C = 0.01** remained the best model in every case.

However, the imbalance strategy did affect the precision–recall tradeoff:

- **class_weight** gave the strongest overall performance according to cross-validation and validation PR-AUC.
- **SMOTE** produced the highest recall and the highest test F1, making it the most aggressive strategy for detecting churners.
- **ADASYN** provided a middle ground between `class_weight` and `SMOTE`.

Since the main tuning criterion in this project was **PR-AUC**, the preferred final choice remains
**class_weight**, while SMOTE and ADASYN can be viewed as recall-oriented alternatives if the business 
objective places greater emphasis on identifying as many at-risk employees as possible.


### Data Split Justification

The dataset contains **1,470 employees**, so I used a **70% / 15% / 15%** split into train, validation,
and test sets. This produced approximately **1,029 training samples**, **220 validation samples**, 
and **221 test samples**.

This split was chosen to balance three needs:
- **Training set (70%)**: large enough to let the models learn meaningful patterns from a relatively 
  small tabular dataset.
- **Validation set (15%)**: reserved for model selection decisions such as threshold tuning and intermediate 
  performance checks.
- **Test set (15%)**: kept completely unseen until the final stage in order to provide an unbiased estimate 
  of generalization performance.

Because the dataset is moderately imbalanced, the split was performed using **stratification**, so that 
the attrition class proportions are preserved across train, validation, and test sets.


### Cross-Validation Design
I used **Stratified K-Fold Cross-Validation (k=5)** during model tuning in order to estimate generalization 
performance more reliably and to reduce sensitivity to a single train/validation split. The folds were 
stratified so that the proportion of attrition cases remained approximately constant in every fold.

In practice, cross-validation was applied to the **training portion** of the data, while the separate 
**validation set** was reserved for threshold selection and final model comparison during development. 
This was done intentionally so that the classification threshold could be chosen on data that had not 
been used during hyperparameter tuning. The **test set** was kept completely untouched until the end, 
providing a final unbiased estimate of model performance.


## Learning Curves of the Winning Logistic Regression Model

The following figures show the learning curves of the winning Logistic Regression model under the two
main `class_weight` experiments:

- **baseline + class_weight**
- **wider + class_weight**

Although both configurations produced the same winning model, hyperparameter (`C = 0.01`), threshold, 
and final performance, I include both curves for completeness. The wider configuration served mainly 
as a robustness check confirming that the baseline result was stable.

### Baseline + class_weight
![Learning curve of Logistic Regression under baseline + class_weight](learning_curves/logistic_learning_curve_data_20260424_143331.png)

### Wider + class_weight
![Learning curve of Logistic Regression under wider + class_weight](learning_curves/logistic_learning_curve_data_20260424_143803.png)

### Interpretation
In both plots, the training PR-AUC decreases gradually as the training-set size increases, while the 
validation PR-AUC improves and the gap between the two curves becomes smaller. This suggests that the
model is not strongly overfitting: it does not simply memorize the training data, and its generalization
improves as more data becomes available. At the same time, the validation performance is not extremely low, 
so the model does not appear to suffer from severe underfitting either. Overall, the learning curves 
support the conclusion that Logistic Regression achieves a reasonable bias–variance tradeoff on this dataset.


### Evaluation Metrics

#### Accuracy
Accuracy measures the overall fraction of correct predictions. It is useful as a basic summary, but it 
is not sufficient by itself in this problem because the dataset is imbalanced. A model could achieve 
relatively high accuracy by predicting mostly the majority class (`no attrition`) while still performing
poorly on employees who actually leave.

#### Precision
Precision measures, among all employees predicted to leave, how many actually left. It is important when 
false alarms are costly. In this project, precision matters because flagging too many employees incorrectly 
may lead to unnecessary HR follow-up actions.

#### Recall
Recall measures, among all employees who actually left, how many were correctly identified by the model.
In this project, recall is particularly important because missing a real churn case means losing the chance 
to intervene before the employee leaves.

#### F1-score
The F1-score is the harmonic mean of precision and recall. It is especially relevant when both false 
positives and false negatives matter, and when the classes are imbalanced. In this project, it was useful 
for threshold selection because it summarizes the tradeoff between identifying churners and limiting 
false alarms.

#### ROC-AUC
ROC-AUC measures the model’s ability to rank positive cases above negative cases across all possible 
thresholds. It is threshold-independent and useful for evaluating general discrimination ability. However, 
in imbalanced problems it may look strong even when minority-class performance is only moderate.

#### PR-AUC
PR-AUC summarizes the precision-recall tradeoff across thresholds. It is more informative than ROC-AUC 
in imbalanced classification because it focuses directly on the positive class, which in this project is 
employee attrition. For this reason, PR-AUC was used as the main model-selection metric.

#### Confusion Matrix
The confusion matrix shows the counts of true positives, true negatives, false positives, and false
negatives. It is especially important because it connects model performance to business cost. In this 
project, a false negative means missing an employee who is truly at risk of leaving, while a false 
positive means unnecessarily flagging an employee who would have stayed.


## Summary Comparison Table

| Experiment | Best Model | Imbalance Strategy | Grid Config | Best Params | Best CV Score | Threshold | Val PR-AUC | Val F1 | Test PR-AUC | Test F1 | Test Recall |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Logistic Regression | class_weight | baseline | `C=0.01` | 0.6863 | 0.61 | 0.6442 | 0.6061 | 0.6554 | 0.5641 | 0.6111 |
| Wider | Logistic Regression | class_weight | wider | `C=0.01` | 0.6863 | 0.61 | 0.6442 | 0.6061 | 0.6554 | 0.5641 | 0.6111 |
| Baseline + SMOTE | Logistic Regression | smote | baseline | `C=0.01` | 0.6717 | 0.59 | 0.5844 | 0.5479 | 0.6436 | 0.5783 | 0.6667 |
| Baseline + ADASYN | Logistic Regression | adasyn | baseline | `C=0.01` | 0.6787 | 0.59 | 0.5997 | 0.5600 | 0.6466 | 0.5679 | 0.6389 |

The table shows that Logistic Regression was consistently selected as the best model across all experiments.
The `class_weight` strategy produced the strongest overall PR-AUC, while SMOTE and ADASYN produced more 
recall-oriented solutions.


## Threshold Selection and Tradeoff

The model outputs probabilities, so a classification threshold is required to convert them into 
final `attrition` / `no attrition` predictions. Instead of using the default threshold of `0.5`, 
I selected the threshold on the validation set by maximizing the **F1-score**.

This choice reflects a tradeoff between:
- **lower thresholds**: usually increase recall, but also increase false positives
- **higher thresholds**: usually increase precision, but may miss more true churn cases

In this project, the selected thresholds were around **0.59–0.61**, which indicates that a slightly
stricter decision rule gave a better balance between identifying real churners and limiting unnecessary 
alerts.

| Imbalance Strategy | Selected Threshold | Validation Precision | Validation Recall | Validation F1 |
|---|---:|---:|---:|---:|
| class_weight | 0.61 | 0.6452 | 0.5714 | 0.6061 |
| smote | 0.59 | 0.5263 | 0.5714 | 0.5479 |
| adasyn | 0.59 | 0.5250 | 0.6000 | 0.5600 |



### Business Perspective

From a business perspective, the cost of a false negative is slightly higher than the cost of a 
false positive. A false negative means the model fails to identify an employee who is truly at risk 
of leaving, which may cause the organization to miss the opportunity to intervene in time. A false positive
means an employee is flagged as at risk even though they would have stayed, which usually leads only to 
an unnecessary review or retention action. Therefore, recall was considered slightly more important than 
precision, while still keeping precision at a reasonable level to avoid too many false alarms.


## Feature Importance Analysis

To better understand the final winning model, I performed a multi-view feature importance analysis
using the selected **Logistic Regression** pipeline. The analysis included:

- **SHAP values** for global and local explanations
- **Permutation importance**
- **Logistic regression coefficients**
- **Point-biserial correlation** between numeric features and the binary attrition target

### Global Interpretation

Across the different methods, a fairly consistent picture emerged. The most influential attrition-related 
features were:

1. **OverTime**
2. **NumCompaniesWorked**
3. **BusinessTravel**
4. **Satisfaction-related variables**  
   (`JobSatisfaction`, `EnvironmentSatisfaction`, `RelationshipSatisfaction`, `JobInvolvement`)
5. **Career stability / seniority variables**  
   (`TotalWorkingYears`, `Age`, `YearsInCurrentRole`, `YearsWithCurrManager`, `YearsAtCompany`)

A second tier of important features also appeared repeatedly:
- **StockOptionLevel**
- **DistanceFromHome**
- **YearsSinceLastPromotion**
- **MaritalStatus**
- **Department**, especially **Sales**

### SHAP Summary Plot

The SHAP summary plot provided the strongest **global explanation** of the final model. It showed that:

- **High overtime** pushes predictions toward **higher attrition risk**
- **More previous companies worked** pushes toward **higher attrition risk**
- **More business travel** pushes toward **higher attrition risk**
- **Lower job and environment satisfaction** push toward **higher attrition risk**
- **Lower total work experience** and **younger age** push toward **higher attrition risk**
- **Lower stock-option level** is associated with **higher attrition risk**
- **Greater distance from home** tends to increase attrition risk

Overall, the SHAP analysis suggests that attrition is mainly associated with a combination of **workload 
pressure**, **mobility burden**, and **weaker organizational attachment**.

### Local SHAP Explanations

To complement the global analysis, I also examined three local SHAP waterfall plots:

- **High-risk employee:** the main risk drivers were overtime, business travel, lower age, lower total 
  working years, lower satisfaction, lower stock-option level, and weaker compensation-to-level signal.
- **Mid-risk employee:** the explanation showed a mixed balance of positive and negative contributions,
  which is expected for an intermediate-risk case.
- **Low-risk employee:** the strongest protective factors were greater experience, longer company tenure,
  greater stability with the current manager, higher satisfaction, and generally stronger attachment to the
  organization.

These local explanations support the global interpretation and show that the model behaves consistently 
across different employee profiles.

### Permutation Importance

Permutation importance largely confirmed the SHAP results. The top raw features included:

- `OverTime_Binary`
- `NumCompaniesWorked`
- `BusinessTravel_Ordinal`
- `YearsSinceLastPromotion`
- `JobLevel`
- `Department`
- `EnvironmentSatisfaction_Ordinal`
- `JobSatisfaction_Ordinal`
- `DistanceFromHome`

The strongest single signal was **overtime**, which consistently appeared as the most important feature. 
This suggests that workload pressure is one of the clearest practical indicators of attrition risk in this 
dataset.

### Logistic Coefficients

Since the final model is Logistic Regression, the model coefficients also provide an interpretable native 
feature-importance view.

Features with **positive coefficients** increase predicted attrition risk, while features with 
**negative coefficients** reduce it. The largest coefficients indicated that attrition risk increases with:

- overtime
- number of companies worked
- business travel
- years since last promotion
- being single
- being in Sales-related roles

Attrition risk decreases with:

- total working years
- older age
- higher stock-option level
- higher job involvement
- higher job/environment/relationship satisfaction
- greater managerial and role stability

### Point-Biserial Correlation

Point-biserial correlation was used to measure the direct statistical relationship between numeric features 
and the binary attrition target. This analysis supported the model-based findings:

- **Positive correlation with attrition:** `OverTime_Binary`, `BusinessTravel_Ordinal`, `DistanceFromHome`
- **Negative correlation with attrition:** `TotalWorkingYears`, `JobLevel_Ordinal`, `YearsInCurrentRole`, `MonthlyIncome`, `Age`, `YearsWithCurrManager`, `StockOptionLevel`, `YearsAtCompany`

This means that attrition is more associated with **overtime, travel, and distance burden**, and less 
associated with **experience, income, seniority, and long-term organizational attachment**.

### Business Interpretation

From a business perspective, the feature importance analysis suggests that employee attrition is 
driven mainly by:

- **workload pressure** (`OverTime`)
- **career instability** (`NumCompaniesWorked`)
- **mobility burden** (`BusinessTravel`, `DistanceFromHome`)
- **weak satisfaction or engagement** (`JobSatisfaction`, `EnvironmentSatisfaction`, `JobInvolvement`)
- **weak long-term attachment** (`StockOptionLevel`, `YearsAtCompany`, `YearsWithCurrManager`, `YearsInCurrentRole`)

This implies that retention strategies should focus especially on employees who combine:
- high overtime,
- frequent travel,
- lower satisfaction,
- shorter tenure or weaker organizational stability,
- and weaker incentive alignment.

These patterns may indicate burnout risk, disengagement, or insufficient long-term commitment to the company.

### Final Conclusion

The feature importance analysis was consistent across SHAP, permutation importance, logistic coefficients,
and point-biserial correlation. The most critical attrition drivers were **overtime**, **career mobility**,
**travel burden**, **employee satisfaction**, and **career stability**. Business-wise, the results suggest 
that attrition is most strongly associated with employees who experience a combination of high work pressure
and weak organizational attachment, while employees with stronger stability, satisfaction, and incentives
are less likely to leave.

