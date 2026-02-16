**Credit Risk Predictor**

    An end-to-end Machine Learning application that predicts whether a borrower is likely to default on a loan.

<img width="1919" height="1018" alt="Screenshot 2026-02-16 013525" src="https://github.com/user-attachments/assets/d9727f33-e772-4193-9a53-9cd457e4cf01" />


<img width="1919" height="1015" alt="Screenshot 2026-02-16 013621" src="https://github.com/user-attachments/assets/d56ea53e-baaa-4a70-8f6b-5e0698ef743c" />

Target Variable

    loan_status
    0 → Not Default
    1 → Default


The project includes feature engineering, multiple model comparison, ensemble learning using Random Forest, stratified cross-validation, and an interactive Streamlit interface for real-time predictions.

Objective

To build a reliable credit risk classification system by:

    Comparing multiple supervised learning algorithms
    
    Applying stratified cross-validation for robust evaluation
    
    Using ensemble learning to improve generalization
    
    Maintaining strict consistency between training and inference

Dataset Overview

The dataset contains borrower financial and credit-related features such as:

    person_age
    
    person_income
    
    person_emp_length
    
    loan_amnt
    
    loan_int_rate
    
    loan_percent_income
    
    cb_person_cred_hist_length
    
    person_home_ownership
    
    loan_intent
    
    loan_grade
    
    cb_person_default_on_file

Binary classification problem:

    0 → Not Default
    
    1 → Default

Data Cleaning & Feature Engineering

Data Validation

    Checked for missing values
    
    Ensured no data leakage
    
    Verified class distribution

Log Transformation

Applied log1p() to:

    person_income
    
    loan_amnt

Reason:
Both features were right-skewed. Log transformation reduced skewness and improved model stability.

Loan-to-Income Ratio

    loan_percent_income = loan_amnt / person_income

This feature captures borrower financial burden and improves predictive power.

Categorical Encoding

    Applied one-hot encoding to:
    
    person_home_ownership
    
    loan_intent
    
    loan_grade
    
    cb_person_default_on_file

Feature Scaling

    Applied StandardScaler to numerical features
    
    Saved scaler for consistent inference

Model Development Strategy

Step 1 — Baseline Model Comparison

    Trained and evaluated:
    
    Logistic Regression
    
    K-Nearest Neighbors (KNN)
    
    Naive Bayes
    
    Decision Tree
    
    Support Vector Machine (SVM)

Among individual classifiers, SVM performed best.

Step 2 — Ensemble Learning

To reduce variance and improve generalization, a bagging-based ensemble was applied:

    Final Model: Random Forest
    
    Random Forest combines:
    
    Multiple decision trees
    
    Bootstrap sampling
    
    Random feature selection
    
    Majority voting

It outperformed all baseline models, including SVM.

Validation Strategy

Stratified 5-Fold Cross Validation

Used:

    StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


Why stratified?

    Preserves class distribution across folds
    
    Provides reliable evaluation for imbalanced datasets

Evaluation metric: ROC-AUC

Final Model Performance (Random Forest)

Cross-Validation ROC-AUC Scores

    [0.8805, 0.8986, 0.8869, 0.8873, 0.8953]

Mean CV ROC-AUC
    
    0.8897


Indicates:

    Strong generalization
    
    Low variance across folds
    
    Stable model performance
    
    Test Set Results

Confusion Matrix:
    
    [[4596   487]
     [ 420   978]]


Classification Report:

    Class	Precision	Recall	F1-score
    0 (Not Default)	0.92	0.90	0.91
    1 (Default)	0.67	0.70	0.68

Overall Metrics:

    Accuracy: 86%
    
    Test ROC-AUC: 0.8895
    
    Mean CV ROC-AUC: 0.8897
    
    Weighted F1-score: 0.86

📌 Interpretation

    Model strongly identifies non-defaulters (Precision 0.92)
    
    Recall of 0.70 for defaulters indicates reasonable detection of risky borrowers
    
    ROC-AUC ≈ 0.89 shows strong separability
    
    Consistent CV scores confirm stable generalization

Application Workflow

The Streamlit application:

    Accepts borrower & loan inputs
    
    Applies:
    
    Log transformation
    
    Loan-to-income calculation
    
    One-hot encoding
    
    Feature scaling

Outputs:

    Default prediction
    
    Default probability
    
    Risk category


Technical Highlights

    Compared 5 classification algorithms
    
    Selected model based on ROC-AUC
    
    Used Stratified K-Fold Cross Validation
    
    Applied ensemble learning (Random Forest)
    
    Maintained preprocessing consistency
    
    Built interactive ML-powered interface

