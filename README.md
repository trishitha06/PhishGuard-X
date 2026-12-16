# PhishGuard-X: Intelligent Phishing URL Detection Using Machine Learning

## 1. Project Overview

PhishGuard-X is a machine learning-based phishing URL detection project that aims to distinguish phishing URLs from legitimate URLs using URL-based lexical and structural features.

The project uses the PhiUSIIL Phishing URL Dataset and explores multiple machine learning algorithms, feature selection techniques, model explainability, and error analysis to develop an effective phishing URL classification model.

The primary model is a reduced-feature LightGBM classifier trained using eight selected URL features.

## 2. Objectives

- Develop a machine learning model to classify phishing and legitimate URLs.
- Perform data cleaning, preprocessing, and duplicate analysis.
- Apply domain-aware data splitting to reduce domain overlap between training and testing.
- Compare Logistic Regression, LightGBM, and XGBoost.
- Identify important URL features using feature importance and SHAP.
- Perform feature ablation to identify a compact feature set.
- Evaluate model performance on a held-out test dataset.
- Investigate HTTPS-related dataset patterns and model errors.

## 3. Dataset

**Dataset:** PhiUSIIL Phishing URL Dataset

The project uses the PhiUSIIL dataset containing 235,795 original records and 56 columns.

Label mapping:

| Label | Class |
|---|---|
| 0 | Phishing |
| 1 | Legitimate |

### Dataset preparation

- Removed duplicate URLs.
- Retained 235,370 records after cleaning.
- Examined duplicate feature patterns and conflicting labels.
- Performed an 80:20 domain-aware training and testing split.
- Created a separate training and validation split.
- Reserved the final test partition for final evaluation.

### Dataset partitions

| Partition | Records |
|---|---:|
| Training and validation combined | 188,296 |
| Model training | 150,637 |
| Validation | 37,659 |
| Final test | 47,074 |

The final test dataset was kept separate from model training and validation.

## 4. Methodology

### Stage 1: Data preprocessing

- Dataset inspection and label verification.
- Duplicate URL analysis.
- Duplicate feature-pattern investigation.
- Domain-aware splitting.
- Feature selection and preparation.
- Missing-value and data-type checks.

### Stage 2: Baseline model development

Three machine learning algorithms were evaluated:

1. Logistic Regression
2. LightGBM
3. XGBoost

### Stage 3: Feature importance and explainability

- LightGBM built-in feature importance.
- SHAP-based feature importance.
- SHAP summary plots.
- SHAP dependence plots.
- Verification of SHAP class direction.

### Stage 4: Feature selection

Feature ablation experiments were conducted using different feature subsets.

The selected eight features are:

1. IsHTTPS
2. NoOfOtherSpecialCharsInURL
3. DomainLength
4. LetterRatioInURL
5. URLLength
6. NoOfDegitsInURL
7. DegitRatioInURL
8. NoOfSubDomain

### Stage 5: Final model development

A reduced LightGBM model was trained using the eight selected features.

An additional seven-feature experiment was conducted by excluding IsHTTPS to investigate its influence on classification performance.

### Stage 6: Evaluation and analysis

- Validation evaluation.
- Unseen feature-pattern evaluation.
- Final held-out test evaluation.
- Confusion matrix analysis.
- False-positive and false-negative analysis.
- HTTPS distribution and mismatch investigation.
- Domain separation verification.

## 5. Experimental Results

### Baseline and feature selection comparison

| Model | Features | Accuracy | Phishing Precision | Phishing Recall | Phishing F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 18 | 99.60% | 99.93% | 99.14% | 99.53% |
| LightGBM | 18 | 99.75% | 99.94% | 99.47% | 99.70% |
| XGBoost | 18 | 99.71% | 99.94% | 99.38% | 99.66% |
| LightGBM Top 8 | 8 | 99.77% | 99.95% | 99.51% | 99.73% |
| LightGBM Without HTTPS | 7 | 99.64% | 99.81% | 99.33% | 99.57% |

The above results are validation results, except for the separately reported final test evaluation.

### Final test results

**Selected model:** Reduced LightGBM

| Metric | Result |
|---|---:|
| Accuracy | 99.77% |
| Phishing Precision | 99.94% |
| Phishing Recall | 99.54% |
| Phishing F1-score | 99.74% |
| Test records | 47,074 |
| Selected features | 8 |

### Final test confusion matrix

| Actual / Predicted | Phishing | Legitimate |
|---|---:|---:|
| Phishing | 20,011 | 93 |
| Legitimate | 13 | 26,957 |

## 6. Feature and Error Analysis

Feature importance and SHAP analysis were used to understand the contribution of individual URL features.

Error analysis identified:

- 93 false negatives.
- 13 false positives.
- 106 total misclassified test records.

An additional HTTPS investigation revealed that all 51,142 records with IsHTTPS = 0 were labelled phishing in the cleaned dataset.

A separate experiment excluding IsHTTPS achieved 99.64% validation accuracy, indicating that the remaining seven features also contain predictive information.

The investigation also identified 493 HTTP URLs with IsHTTPS = 1, distributed across 92 unique domains.

These observations indicate a strong dataset-specific relationship between HTTPS and the target labels. They should be considered when interpreting the reported performance.

## 7. Project Structure

```text
PhishGuard-X/
│
├── datasets/
│   ├── PhiUSIIL.csv
│   ├── PhiUSIIL_cleaned.csv
│   ├── PhiUSIIL_train.csv
│   ├── PhiUSIIL_test.csv
│   ├── PhiUSIIL_train_selected.csv
│   ├── PhiUSIIL_test_selected.csv
│   ├── X_train_model.csv
│   ├── X_val.csv
│   ├── y_train.csv
│   └── y_val.csv
│
├── models/
│   ├── logistic_regression.pkl
│   ├── logistic_scaler.pkl
│   ├── lightgbm_model.pkl
│   ├── lightgbm_top8.pkl
│   ├── lightgbm_top8_features.json
│   ├── lightgbm_without_https.pkl
│   ├── lightgbm_without_https_features.json
│   └── xgboost_model.pkl
│
├── results/
│   ├── model_comparison.csv
│   ├── research_experimental_summary.csv
│   ├── feature_ablation_comparison.csv
│   ├── https_ablation_comparison.csv
│   ├── final_test_metrics.csv
│   ├── final_test_predictions.csv
│   ├── final_test_errors.csv
│   ├── lightgbm_feature_importance.csv
│   ├── shap_feature_importance.csv
│   ├── shap_summary.png
│   ├── shap_feature_importance.png
│   └── SHAP dependence plots
│
├── baseline_model.py
├── lightgbm_model.py
├── xgboost_model.py
├── clean_dataset.py
├── domain_split.py
├── validation_split.py
├── prepare_data.py
├── feature_selection.py
├── feature_ablation.py
├── feature_importance.py
├── shap_analysis.py
├── train_reduced_model.py
├── evaluate_reduced_model.py
├── final_test_evaluation.py
├── train_without_https.py
├── generate_research_summary.py
└── README.md
```

*The structure above highlights the main project files; additional diagnostic scripts and result files are also included in the repository.*

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- XGBoost
- SHAP
- Matplotlib
- Joblib

## 9. Execution

Run the Python scripts from the project root directory.

The main development workflow is:

1. Inspect and clean the dataset.
2. Perform duplicate and label analysis.
3. Create domain-aware training and testing partitions.
4. Prepare model training and validation datasets.
5. Train baseline models.
6. Compare model performance.
7. Perform feature importance and SHAP analysis.
8. Conduct feature ablation.
9. Train the reduced LightGBM model.
10. Evaluate the final model on the held-out test partition.

The existing saved models and result files are available in their respective folders.

## 10. Limitations

- The experiments use the PhiUSIIL dataset.
- The reported performance does not establish generalization to unrelated datasets or live URLs.
- The dataset exhibits a strong association between HTTPS status and class labels.
- URL-based features alone cannot capture every characteristic of a phishing website.
- The model has not been validated through a live URL monitoring or browser integration system.
- Further evaluation on independently collected datasets is required.

## 11. Future Scope

- Evaluate the model on independent phishing URL datasets.
- Investigate dataset-specific feature-label associations.
- Explore URL-based feature engineering.
- Study model calibration and classification thresholds.
- Develop a user-friendly phishing URL detection interface.
- Explore real-time URL analysis and browser integration.

## 12. Conclusion

PhishGuard-X demonstrates a machine learning-based approach to phishing URL classification using URL lexical and structural features.

Among the evaluated models, the reduced LightGBM classifier using eight selected features achieved 99.77% accuracy on the held-out PhiUSIIL test partition.

Feature importance, SHAP analysis, feature ablation, and error analysis were used to investigate model behaviour. The HTTPS investigation also highlighted the importance of considering dataset characteristics when interpreting high classification performance.

The project provides a foundation for further research into explainable and reliable phishing URL detection systems.
