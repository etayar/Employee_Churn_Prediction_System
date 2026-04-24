## Model Comparison Summary

### Baseline Search Configuration
In the baseline hyperparameter search, the best-performing model was **Logistic Regression** 
with **class balancing** and regularization strength **C = 0.01**. The best cross-validation 
score was **0.6863**.

After selecting the model, threshold tuning on the validation set identified an optimal classification 
threshold of **0.61** based on the **F1-score**.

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