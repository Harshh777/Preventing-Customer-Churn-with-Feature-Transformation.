# Preventing Customer Churn with Feature Engineering & Model Evaluation

## Project Overview
This project focuses on predicting customer churn using engineered features derived from customer tenure, service usage, and billing behavior. Multiple machine learning models are trained and evaluated to identify the most effective approach for churn prediction.

The workflow emphasizes:
- Domain-driven feature engineering
- Exploratory data analysis with visualization
- Evaluation of alternative classification models
- Performance comparison using standard metrics

---

## Dataset
The dataset contains customer-level information such as:
- Tenure
- Monthly and total charges
- Contract type
- Payment method
- Subscribed services
- Churn label (target variable)

Categorical variables are encoded using one-hot encoding.

---

## Tools & Libraries
- Python
- pandas, numpy
- matplotlib, seaborn
- scikit-learn

---

## Feature Engineering
The following engineered features were created to improve predictive power:

### Cost & Interaction Features
- **AvgMonthlySpend** = TotalCharges / (tenure + 1)
- **Tenure_Charges_Interaction** = tenure × MonthlyCharges
- **HighCharge_LongTenure** (binary indicator)

### Service Usage Feature
- **NumServices**: Count of subscribed services per customer

### Contract & Payment Risk Indicators
- **IsMonthToMonth**
- **IsElectronicCheck**

### Customer Lifecycle Segmentation
- **TenureBucket**: New, Early, Mid, Long-term customers

Each feature was validated using concise visualizations.

---

## Data Preprocessing
- One-hot encoding for categorical variables
- Train–test split with stratification
- Feature scaling using `StandardScaler` (for scale-sensitive models)

---

## Models Evaluated
The following classification models were trained and evaluated:

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier
- Support Vector Machine (RBF kernel)

Tree-based models were trained on raw features, while Logistic Regression and SVM used scaled features.

---

## Evaluation Metrics
Models were compared using:
- Accuracy
- F1 Score
- ROC-AUC Score

All metrics were computed on the held-out test set.

---

## Results
A consolidated comparison table and bar chart were used to analyze model performance across metrics.  
This allowed clear identification of models that perform well on churn prediction using engineered features.

---

## Conclusion
Feature engineering significantly improves model performance by incorporating customer behavior, usage intensity, and contract risk. Ensemble models such as Random Forest and Gradient Boosting generally outperform linear models, while Logistic Regression provides a strong interpretable baseline.

