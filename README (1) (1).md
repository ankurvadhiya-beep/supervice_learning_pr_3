# Risk Alert Classifier

## Project Overview

The **Risk Alert Classifier** is a machine learning classification
project designed to identify digital banking customers who may be at
high risk of payment default or potentially fraudulent behaviour.

The project builds and evaluates a classification pipeline using
customer demographic, transaction, and credit-behaviour information. It
compares multiple classification algorithms, handles imbalanced target
classes, tunes model hyperparameters, and selects a final model with
particular attention to identifying high-risk customers.

-   **Project title:** Risk Alert Classifier
-   **Project duration:** 6 hours
-   **Problem domain:** Digital Banking / Customer Risk Prediction
-   **Programming language:** Python
-   **Development environment:** Jupyter Notebook
-   **Dataset:** `Risk_Alert_Classifier_Dataset_4600.xlsx`
-   **Target column:** `risk_status`

> This project is an educational machine learning exercise. Model
> predictions should not be used as the sole basis for real banking,
> credit, fraud, or customer decisions.

------------------------------------------------------------------------

## Table of Contents

1.  [Objective](#objective)
2.  [Problem Statement](#problem-statement)
3.  [Dataset Description](#dataset-description)
4.  [Project Workflow](#project-workflow)
5.  [Technologies and Libraries](#technologies-and-libraries)
6.  [Project Setup](#project-setup)
7.  [Implementation Details](#implementation-details)
8.  [Evaluation Metrics](#evaluation-metrics)
9.  [Expected Project Outputs](#expected-project-outputs)
10. [How to Run the Project](#how-to-run-the-project)
11. [Important Notes](#important-notes)
12. [Conclusion](#conclusion)

------------------------------------------------------------------------

## Objective

The objective of this project is to design, evaluate, and optimize a
classification system that predicts high-risk customer behaviour.

The project includes:

-   Implementing multiple classification algorithms.
-   Evaluating models using suitable classification metrics.
-   Identifying and handling missing values.
-   Handling imbalanced target classes using sampling techniques.
-   Comparing Logistic Regression, Decision Tree, and Random Forest
    models.
-   Improving model performance through hyperparameter tuning.
-   Evaluating models using ROC curves and AUC-ROC scores.
-   Selecting a final model while giving priority to identifying
    high-risk customers.

------------------------------------------------------------------------

## Problem Statement

A digital banking platform wants to build an **early-warning system**
that identifies high-risk customers who may default on payments or
engage in fraudulent behaviour.

The dataset contains customer demographic, behavioural,
transaction-related, and credit-related features. The target classes are
imbalanced: low-risk customers form the majority, while high-risk
customers form a smaller minority.

The task is to build a robust classification pipeline that:

1.  Identifies high-risk customers.
2.  Handles class imbalance effectively.
3.  Evaluates model performance using appropriate classification
    metrics.
4.  Improves model performance using hyperparameter tuning.
5.  Explains the business impact of false-positive and false-negative
    predictions.

------------------------------------------------------------------------

## Dataset Description

The Excel dataset contains **4,600 rows and 19 columns**.

### Target Variable

The target column is `risk_status`.

  Value   Meaning
  ------- -----------
  0       Low Risk
  1       High Risk

### Dataset Columns

  -----------------------------------------------------------------------
  Column                              Description
  ----------------------------------- -----------------------------------
  `customer_id`                       Unique customer identifier

  `age`                               Customer age

  `gender`                            Customer gender category

  `region`                            Customer region

  `employment_type`                   Customer employment category

  `annual_income_inr`                 Annual income in INR

  `credit_score`                      Customer credit score

  `credit_utilization_ratio`          Credit utilization ratio

  `missed_payments_12m`               Missed payments during the last 12
                                      months

  `avg_late_payment_days`             Average number of late payment days

  `monthly_transaction_count`         Number of monthly transactions

  `monthly_spend_inr`                 Monthly spending in INR

  `cash_advance_count_6m`             Cash advances during the last 6
                                      months

  `complaints_last_6m`                Customer complaints during the last
                                      6 months

  `failed_login_attempts_3m`          Failed login attempts during the
                                      last 3 months

  `account_tenure_months`             Account age in months

  `last_transaction_date`             Date of the customer's last
                                      transaction

  `debt_balance_inr`                  Customer debt balance in INR

  `risk_status`                       Target class: 0 = Low Risk, 1 =
                                      High Risk
  -----------------------------------------------------------------------

### Target Class Distribution

The supplied dataset has the following class distribution:

  Risk Status       Number of Records   Approximate Percentage
  --------------- ------------------- ------------------------
  Low Risk (0)                  4,043                   87.89%
  High Risk (1)                   557                   12.11%
  **Total**                 **4,600**                 **100%**

The target variable is imbalanced. Therefore, accuracy alone is not
sufficient to evaluate the model.

### Missing Values

The supplied dataset contains missing values in these columns:

  Column                         Missing Values
  ---------------------------- ----------------
  `age`                                     140
  `region`                                  102
  `employment_type`                         144
  `annual_income_inr`                       166
  `credit_score`                            216
  `credit_utilization_ratio`                147
  `monthly_spend_inr`                       129

The project uses KNN Imputation for numerical features and most-frequent
imputation for categorical features.

The supplied dataset has no duplicate rows according to the initial
dataset check.

------------------------------------------------------------------------

## Project Workflow

The project follows the assignment sections from Part A to Part H.

### Part A: Conceptual Understanding (Theory)

The notebook answers these six theory questions:

1.  What is Logistic Regression and why is it suitable for
    classification?
2.  Explain classification performance metrics and why accuracy alone is
    insufficient.
3.  Define Type-I Error and Type-II Error in the context of risk
    prediction.
4.  Explain Precision, Recall, F1-Score, TPR, and FPR.
5.  What is AUC-ROC and how does it help in evaluating classifiers?
6.  Why does imbalanced data create problems in classification models?

### Part B: Dataset Understanding and Preparation

Tasks:

1.  Load the Excel dataset using pandas.
2.  Identify input features and the target variable.
3.  Check dataset shape, column names, data types, and missing values.
4.  Convert `last_transaction_date` into a datetime value.
5.  Create `days_since_last_transaction` from the latest transaction
    date in the dataset.
6.  Remove `customer_id` and the original date column from the model
    input.
7.  Split the dataset into training and testing sets using an 80:20
    ratio.
8.  Use `stratify=y` to preserve the target class distribution.
9.  Apply KNN Imputer to numerical features.
10. Apply most-frequent imputation and one-hot encoding to categorical
    features.
11. Fit preprocessing on training data and transform the test data
    without fitting on it.

### Part C: Baseline Classification Model

A Logistic Regression model is used as the baseline classifier.

Tasks:

1.  Train Logistic Regression on the processed training data.
2.  Predict the target class for the test data.
3.  Generate a confusion matrix.
4.  Calculate Accuracy, Precision, Recall, and F1-Score.
5.  Identify True Positives, True Negatives, False Positives, and False
    Negatives.
6.  Explain Type-I and Type-II errors.

### Part D: Handling Imbalanced Data

The project demonstrates the impact of class imbalance and applies four
techniques to the training data:

-   **Under-Sampling:** Reduces the number of majority-class samples.
-   **Over-Sampling:** Duplicates minority-class samples to increase
    their representation.
-   **SMOTE:** Creates synthetic minority-class samples.
-   **ADASYN:** Creates synthetic minority-class samples with more focus
    on difficult-to-learn observations.

Logistic Regression is trained on each resampled training dataset. The
models are evaluated on the same untouched test set using:

-   Recall for the high-risk class.
-   F1-Score.
-   AUC-ROC.

The results are compared with the baseline model.

### Part E: Tree-Based Classification Models

The project implements:

1.  **Decision Tree Classifier**
    -   Trains a Decision Tree model.
    -   Compares training and testing accuracy to check for possible
        overfitting.
2.  **Random Forest Classifier**
    -   Trains an ensemble of decision trees.
    -   Uses class weighting to help account for class imbalance.
3.  **Model Comparison**
    -   Compares Decision Tree and Random Forest using Accuracy,
        Precision, Recall, and F1-Score.

### Part F: Hyperparameter Tuning

The project uses two model optimization techniques:

1.  **RandomizedSearchCV**
    -   Searches selected Decision Tree hyperparameters.
    -   Searches selected Random Forest hyperparameters.
    -   Uses cross-validation and Recall as the scoring metric.
2.  **GridSearchCV**
    -   Selects the model family with the better RandomizedSearchCV
        cross-validation Recall.
    -   Performs a more focused grid search on that model.
    -   Compares tuned and untuned model performance.

### Part G: Model Evaluation and ROC Analysis

Tasks:

1.  Generate ROC curves for the trained models.
2.  Calculate AUC-ROC scores.
3.  Compare AUC-ROC values.
4.  Compare models using Recall and AUC-ROC.
5.  Select a candidate final model, prioritizing Recall and then
    AUC-ROC.
6.  Display the selected model's confusion matrix.

The project gives priority to Recall because a False Negative means that
an actual high-risk customer was incorrectly predicted as low risk.

### Part H: Final Analysis and Reporting

The final notebook produces:

-   Best candidate model name.
-   Classification report.
-   Confusion matrix.
-   Model comparison table.
-   Business interpretation of False Positives and False Negatives.
-   CSV files containing evaluation results.
-   Final project conclusion.

------------------------------------------------------------------------

## Technologies and Libraries

  -----------------------------------------------------------------------
  Technology / Library                Purpose
  ----------------------------------- -----------------------------------
  Python                              Main programming language

  Jupyter Notebook                    Writing and running code

  pandas                              Loading and handling tabular data

  NumPy                               Numerical operations

  Matplotlib                          Data visualization

  Seaborn                             Statistical plots and confusion
                                      matrix visualization

  scikit-learn                        Preprocessing, classification,
                                      model evaluation, and tuning

  imbalanced-learn                    Under-Sampling, Over-Sampling,
                                      SMOTE, and ADASYN

  openpyxl                            Reading Excel files

  SciPy                               Randomized hyperparameter search
                                      distributions
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## Project Setup

### 1. Install Python

Install Python and Jupyter Notebook, or use Anaconda Navigator.

### 2. Install Required Libraries

Run this command in a Jupyter Notebook cell or terminal:

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn openpyxl scipy jupyter
```

### 3. Download the Dataset

Keep the Excel dataset in the project folder.

Dataset filename:

``` text
Risk_Alert_Classifier_Dataset_4600.xlsx
```

### 4. Create a Jupyter Notebook

Create a notebook named:

``` text
Risk_Alert_Classifier.ipynb
```

### 5. Keep the Dataset and Notebook Together

Example folder structure:

``` text
Risk-Alert-Classifier/
│
├── Risk_Alert_Classifier.ipynb
├── Risk_Alert_Classifier_Dataset_4600.xlsx
├── README.md
│
├── Part_D_Balancing_Comparison.csv
├── Part_E_Tree_Comparison.csv
├── Part_G_AUC_Comparison.csv
├── Final_Model_Evaluation.csv
├── Best_Model_Confusion_Matrix.csv
└── Final_Classification_Report.csv
```

The CSV files are generated after running the relevant notebook cells.

------------------------------------------------------------------------

## Evaluation Metrics

The project uses the following classification metrics.

### 1. Accuracy

The proportion of all predictions that are correct.

``` text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

### 2. Precision

The proportion of predicted high-risk customers who are actually
high-risk.

``` text
Precision = TP / (TP + FP)
```

### 3. Recall (True Positive Rate)

The proportion of actual high-risk customers correctly identified.

``` text
Recall = TP / (TP + FN)
```

### 4. F1-Score

The harmonic mean of Precision and Recall.

``` text
F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
```

### 5. False Positive Rate

The proportion of actual low-risk customers incorrectly predicted as
high-risk.

``` text
FPR = FP / (FP + TN)
```

### 6. AUC-ROC

The Area Under the Receiver Operating Characteristic Curve. It measures
how well the model distinguishes between the two classes across
different classification thresholds.

### Confusion Matrix

                     Predicted Low Risk    Predicted High Risk
  ------------------ --------------------- ---------------------
  Actual Low Risk    True Negative (TN)    False Positive (FP)
  Actual High Risk   False Negative (FN)   True Positive (TP)

### Business Meaning of Errors

-   **False Positive (Type-I Error):** A low-risk customer is
    incorrectly classified as high-risk. This may lead to unnecessary
    checks or inconvenience.
-   **False Negative (Type-II Error):** A high-risk customer is
    incorrectly classified as low-risk. This may cause the bank to miss
    a customer who needs further review.

For this project, Recall for the high-risk class is especially
important. However, Precision, F1-Score, AUC-ROC, and the operational
cost of false alerts should also be considered.

------------------------------------------------------------------------

## Expected Project Outputs

After running the notebook successfully, the following evaluation files
are saved:

  -----------------------------------------------------------------------
  Output File                         Description
  ----------------------------------- -----------------------------------
  `Part_D_Balancing_Comparison.csv`   Comparison of original data and
                                      balancing techniques

  `Part_E_Tree_Comparison.csv`        Decision Tree and Random Forest
                                      comparison

  `Part_G_AUC_Comparison.csv`         AUC-ROC comparison of models

  `Final_Model_Evaluation.csv`        Final model evaluation metrics

  `Best_Model_Confusion_Matrix.csv`   Confusion matrix of the selected
                                      candidate model

  `Final_Classification_Report.csv`   Precision, Recall, F1-Score, and
                                      support report
  -----------------------------------------------------------------------

The notebook also displays charts such as:

-   Original class distribution.
-   Confusion matrices.
-   Sampling technique comparison.
-   Decision Tree vs Random Forest comparison.
-   ROC curves.
-   AUC-ROC comparison.

Actual model scores depend on the data, preprocessing, library versions,
and training process. They should be copied from the notebook outputs
rather than assumed in advance.

------------------------------------------------------------------------

## How to Run the Project

1.  Download or clone the project folder.
2.  Place the Excel dataset in the same folder as the notebook.
3.  Install all required Python libraries.
4.  Open `Risk_Alert_Classifier.ipynb` in Jupyter Notebook.
5.  Run the notebook cells in order, from the beginning to the end.
6.  Check the outputs after each section.
7.  Review the graphs and model comparison tables.
8.  Confirm the selected model and its test-set performance.
9.  Use the generated CSV files as supporting evaluation results.
10. Include the final results and business interpretation in the project
    report.

If the notebook cannot find the Excel file, check that the filename and
folder path are correct.

------------------------------------------------------------------------

## Important Notes

-   Always split the data into training and testing sets before fitting
    preprocessing steps or applying sampling techniques.
-   Fit the imputer, scaler, and encoder using training data only.
    Transform the test data using the fitted preprocessing object.
-   Apply Under-Sampling, Over-Sampling, SMOTE, and ADASYN only to the
    training data. Do not resample the test set.
-   Keep the original test set unchanged for fair model evaluation.
-   Use stratified splitting to preserve the target class distribution.
-   Accuracy alone can be misleading when the target classes are
    imbalanced.
-   A high Recall can be useful for finding high-risk customers, but it
    may also increase false-positive alerts.
-   The model selected by the notebook is a candidate based on the
    stated evaluation priority. It should be reviewed against business
    requirements before any real-world use.
-   Results may vary when library versions, data, random seeds, or model
    settings change.

------------------------------------------------------------------------

## Conclusion

The Risk Alert Classifier project demonstrates a complete machine
learning classification workflow for identifying high-risk customers in
a digital banking dataset.

It covers data understanding, missing-value handling, feature
preparation, Logistic Regression, class-imbalance handling, Decision
Tree, Random Forest, hyperparameter tuning, and ROC-AUC evaluation.

By comparing multiple models and focusing on Recall, the project aims to
reduce the number of high-risk customers incorrectly classified as
low-risk. The final evaluation results provide a basis for selecting and
reviewing a suitable classification model.

**Project Status:** Complete the notebook execution and insert the
actual evaluation results before final submission.

------------------------------------------------------------------------

**"Quality is our Motto."**
