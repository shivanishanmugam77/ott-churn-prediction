# OTT / Netflix Customer Churn Prediction

End-to-end churn analysis and prediction on the public Kaggle *Netflix Customer Churn* dataset (5,000 customers, 14 columns): data-quality checks, EDA, leakage-free modelling, tuning, explainability, risk segmentation and a business-impact estimate.

> **Important:** this dataset is documented as **synthetic**, simulating a Netflix-like service. All findings describe this dataset, not real Netflix customers.

## Workflow
1. Load data directly from a public URL (no manual download)
2. Data quality checks (missing values, duplicates, impossible values)
3. Exploratory data analysis
4. Stratified train/test split with a scikit-learn `Pipeline` (scaling + one-hot encoding fitted on training data only)
5. Compare 7 models with 5-fold cross-validation: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, KNN, SVM
6. Hyperparameter tuning of the best model (GridSearchCV)
7. Final evaluation on the untouched test set
8. Explainability with permutation importance
9. Customer risk segments from out-of-sample (cross-validated) scores
10. Business impact (revenue at risk and a what-if retention scenario)
11. Save the pipeline with `joblib` and predict for a new customer

## Results
| Item | Value |
|---|---|
| Best model (by CV ROC-AUC) | XGBoost (tuned) |
| Best params | learning_rate 0.1, max_depth 3, n_estimators 400 |
| Test accuracy | 0.995 |
| Test precision / recall / F1 | 0.996 / 0.994 / 0.995 |
| Test ROC-AUC / PR-AUC | 0.9998 / 0.9998 |
| Churn rate | 50.3% (2,515 of 5,000) |
| Monthly fee revenue from churned customers | $33,010 (about $396,118 annualised) |

**Reading these honestly:** scores this close to perfect are unusual for real churn data. Combined with the dataset's synthetic label, this likely means the labels were generated from a few features by a simple rule. The numbers show how learnable this dataset is, not how the model would perform on real customers. The retention what-if (10% save rate) is an adjustable assumption, not a finding.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook ott_churn_prediction.ipynb
```
The notebook downloads the dataset itself, so an internet connection is needed. Running it creates `churn_model.joblib`.
