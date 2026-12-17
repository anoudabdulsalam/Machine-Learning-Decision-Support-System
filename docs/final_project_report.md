# Telco Customer Churn Prediction and Decision Support System

## 1. Project Overview

This project develops a machine learning-based decision support system to predict customer churn in a telecommunications company.

The system identifies customers who are likely to discontinue their services and provides risk categories and retention recommendations to support customer retention strategies.

The project follows a structured machine learning workflow, from data exploration and preprocessing to model training, interpretation, prediction, and final evaluation.

## 2. Project Objectives

- Understand customer characteristics and identify patterns associated with churn.
- Prepare and preprocess customer data for machine learning.
- Compare multiple classification algorithms.
- Select and evaluate a suitable churn prediction model.
- Interpret model predictions using feature importance and SHAP.
- Optimize the classification threshold to prioritize churn detection.
- Categorize customers according to their predicted churn risk.
- Support retention decisions through customer-level predictions and recommendations.

## 3. Dataset

The project uses the Telco Customer Churn dataset.

The dataset contains customer demographic information, subscribed services, account information, billing details, and the target variable, `Churn`.

The target variable was encoded as:

- `0`: Customer does not churn.
- `1`: Customer churns.

The `customerID` column was excluded from model training because it is an identifier rather than a predictive feature.

## 4. Methodology

### Phase 1: Data Understanding and Exploration

The dataset was examined to understand its structure, feature distributions, missing values, and relationships with customer churn.

Exploratory data analysis was conducted to identify patterns and potential data quality issues.

### Phase 2: Data Preprocessing

The preprocessing workflow included:

- Converting `TotalCharges` to numeric values.
- Handling missing values.
- Removing the customer identifier.
- Encoding the target variable.
- Splitting the dataset using stratified sampling.
- Building a preprocessing pipeline for numerical and categorical features.

The dataset was divided into:

- Training set: 5,634 customers.
- Testing set: 1,409 customers.

A random seed of 30 was used to support reproducibility.

### Phase 3: Model Comparison

Multiple classification algorithms were evaluated using stratified cross-validation.

Models were compared using accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.

Gradient Boosting achieved the highest cross-validation PR-AUC among the evaluated models and was selected for subsequent development.

### Phase 4: Model Training and Evaluation

The selected Gradient Boosting model was trained using the training dataset and evaluated on the held-out test dataset.

At the default classification threshold of 0.50, the model achieved:

| Metric | Result |
|---|---:|
| Accuracy | 79.56% |
| Precision | 65.47% |
| Recall | 48.66% |
| F1-score | 0.5583 |
| ROC-AUC | 0.8343 |
| PR-AUC | 0.6377 |

### Phase 5: Model Interpretation

Model interpretation was performed using:

- Built-in feature importance.
- Permutation feature importance.
- SHAP explanations.

The analysis identified contract type and customer tenure as particularly important features.

Other relevant features included internet service, technical support, online security, and monthly charges.

These findings describe model associations and should not be interpreted as proof of causal relationships.

### Phase 6: Churn Prediction and Decision Support

Out-of-fold training predictions were used to select a classification threshold by maximizing the F2-score.

The selected threshold was:

**0.13**

The system also introduced three customer risk categories:

| Category | Probability range |
|---|---|
| Low | Below 0.30 |
| Medium | 0.30 to below 0.60 |
| High | 0.60 and above |

Individual and batch prediction functionality was developed, together with risk-based retention recommendations.

### Phase 7: Final Evaluation

The final evaluation compared the default threshold of 0.50 with the optimized threshold of 0.13 on the held-out test dataset.

#### 7.1 Threshold Comparison

| Metric | Default (0.50) | Optimized (0.13) |
|---|---:|---:|
| Accuracy | 79.56% | 63.88% |
| Precision | 65.47% | 41.80% |
| Recall | 48.66% | 91.98% |
| F1-score | 0.5583 | 0.5748 |
| F2-score | 0.5130 | 0.7417 |
| ROC-AUC | 0.8343 | 0.8343 |
| PR-AUC | 0.6377 | 0.6377 |

The optimized threshold substantially increased recall and F2-score, reducing the number of missed churners.

However, this improvement came with lower precision and more false-positive predictions.

#### 7.2 Confusion Matrix Comparison

Default threshold:

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 939 | 96 |
| Actual Churn | 192 | 182 |

Optimized threshold:

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 556 | 479 |
| Actual Churn | 30 | 344 |

The optimized threshold identified 344 of the 374 actual churners, compared with 182 at the default threshold.

#### 7.3 Risk Segmentation Evaluation

The test customers were grouped into three risk categories.

| Risk Category | Customers | Actual Churners | Actual Churn Rate | Average Predicted Probability |
|---|---:|---:|---:|---:|
| Low | 868 | 92 | 10.60% | 10.64% |
| Medium | 349 | 150 | 42.98% | 43.12% |
| High | 192 | 132 | 68.75% | 71.93% |

The observed churn rate increased consistently across the low-, medium-, and high-risk groups.

This supports the usefulness of the risk categories for customer segmentation.

## 5. Final Findings

The project demonstrates that machine learning can support customer churn prediction and retention decision-making.

The main findings are:

1. Gradient Boosting provided the strongest cross-validation PR-AUC among the evaluated models.
2. Customer contract type and tenure were important predictors.
3. The default threshold provided higher precision and accuracy.
4. The optimized threshold substantially improved churn detection.
5. Risk segmentation distinguished groups with meaningfully different observed churn rates.
6. The resulting system provides customer-level predictions and retention recommendations.

## 6. Limitations

- The model was evaluated on a single held-out test dataset.
- The optimized threshold increases false-positive predictions.
- Customer-level recommendations are rule-based and have not been validated through a real retention campaign.
- Feature importance and SHAP explanations identify model associations rather than causal effects.
- Probability calibration requires further dedicated evaluation.
- The model's performance may change as customer behavior and business conditions evolve.

## 7. Future Improvements

Potential improvements include:

- Testing additional machine learning algorithms.
- Performing dedicated probability calibration analysis.
- Evaluating the financial costs and benefits of retention campaigns.
- Testing the system using new customer data.
- Developing a user-friendly dashboard for business stakeholders.
- Monitoring model performance and retraining when necessary.

## 8. Conclusion

This project developed an end-to-end machine learning workflow for telecommunications customer churn prediction and decision support.

The final Gradient Boosting model achieved a test ROC-AUC of 0.8343 and PR-AUC of 0.6377.

By optimizing the classification threshold,