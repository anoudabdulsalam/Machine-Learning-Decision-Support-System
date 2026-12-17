# Telco Customer Churn Prediction and Decision Support System

An end-to-end machine learning project that predicts telecommunications customer churn, identifies high-risk customers, and supports data-driven customer retention decisions.

## Project Overview

Customer churn is a major challenge for telecommunications companies. Retaining existing customers requires identifying customers who are likely to discontinue their services.

This project develops a machine learning-based decision support system using customer demographic, service, and billing information to predict churn and categorize customers according to their risk.

## Project Objectives

- Explore and understand customer churn patterns.
- Clean and preprocess customer data.
- Compare multiple classification algorithms.
- Train and evaluate a churn prediction model.
- Interpret predictions using feature importance and SHAP.
- Optimize the classification threshold.
- Categorize customers into low-, medium-, and high-risk groups.
- Generate customer-level predictions and retention recommendations.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SHAP
- Joblib
- Jupyter Notebook

## Project Structure

```text
ML-Decision-Support-System/
│
├── data/
│   ├── telco.csv
│   ├── train.csv
│   └── test.csv
│
├── models/
│   ├── best_churn_model.joblib
│   ├── model_info.json
│   └── churn_decision_support_info.json
│
├── results/
│   ├── Phase 3 model comparison results
│   ├── Phase 4 training and evaluation results
│   ├── Phase 5 interpretation results
│   ├── Phase 6 prediction and decision support results
│   └── Phase 7 final evaluation results
│
├── docs/
│   └── final_project_report.md
│
├── 01_explore.ipynb
├── 02_preprocessing.ipynb
├── 03_models.ipynb
├── 03_model_training.ipynb
├── 04_model_interpretation.ipynb
├── 05_churn_prediction.ipynb
├── 06_final_evaluation.ipynb
│
├── preprocessing.py
├── requirements.txt
└── README.md
```

## Machine Learning Workflow

The project is organized into seven development phases.

| Phase | Description |
|---|---|
| Phase 1 | Data understanding and exploratory data analysis |
| Phase 2 | Data preprocessing and stratified splitting |
| Phase 3 | Classification model comparison |
| Phase 4 | Model training and evaluation |
| Phase 5 | Model interpretation and SHAP analysis |
| Phase 6 | Churn prediction and decision support |
| Phase 7 | Final evaluation and reporting |

## Selected Machine Learning Model

**Gradient Boosting Classifier**

Gradient Boosting was selected based on its cross-validation PR-AUC performance among the evaluated models.

The model was evaluated using a held-out test dataset containing 1,409 customers.

### Default Threshold Performance

The default classification threshold is 0.50.

| Metric | Result |
|---|---:|
| Accuracy | 79.56% |
| Precision | 65.47% |
| Recall | 48.66% |
| F1-score | 0.5583 |
| ROC-AUC | 0.8343 |
| PR-AUC | 0.6377 |

### Optimized Threshold Performance

The classification threshold was optimized using stratified five-fold out-of-fold predictions and the F2-score.

**Selected threshold: 0.13**

| Metric | Result |
|---|---:|
| Accuracy | 63.88% |
| Precision | 41.80% |
| Recall | 91.98% |
| F1-score | 0.5748 |
| F2-score | 0.7417 |
| ROC-AUC | 0.8343 |
| PR-AUC | 0.6377 |

The optimized threshold prioritizes identifying potential churners. It increases recall substantially and reduces missed churn cases, at the cost of additional false-positive predictions.

### Confusion Matrix Comparison

| Measure | Default (0.50) | Optimized (0.13) |
|---|---:|---:|
| True Negatives | 939 | 556 |
| False Positives | 96 | 479 |
| False Negatives | 192 | 30 |
| True Positives | 182 | 344 |

The optimized threshold identifies 344 of the 374 actual churners, compared with 182 using the default threshold.

## Customer Risk Segmentation

The decision support system categorizes customers into three risk levels based on their predicted churn probabilities.

| Risk Category | Probability Range |
|---|---|
| Low Risk | Below 0.30 |
| Medium Risk | 0.30 to below 0.60 |
| High Risk | 0.60 and above |

### Risk Segmentation Evaluation

The following results were obtained from the held-out test dataset.

| Risk Category | Customers | Actual Churners | Actual Churn Rate | Average Predicted Probability |
|---|---:|---:|---:|---:|
| Low | 868 | 92 | 10.60% | 10.64% |
| Medium | 349 | 150 | 42.98% | 43.12% |
| High | 192 | 132 | 68.75% | 71.93% |

The observed churn rate increases consistently across the three risk categories, demonstrating the usefulness of the segmentation for prioritizing customer retention efforts.

## Model Interpretation

Model interpretation was conducted using:

- Built-in feature importance.
- Permutation feature importance.
- SHAP analysis.

The analysis identified contract type and customer tenure as particularly important predictors of churn.

Other relevant features included internet service, technical support, online security, and monthly charges.

These results describe associations learned by the model and should not be interpreted as causal relationships.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/anoudabdulsalam/Machine-Learning-Decision-Support-System.git
```

Navigate to the project directory:

```bash
cd Machine-Learning-Decision-Support-System
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the project notebooks and follow the development workflow, beginning with:

`01_explore.ipynb`

**Note:** The project uses saved datasets, preprocessing pipelines, and trained model artifacts. Run the notebooks in the appropriate phase order when reproducing the complete workflow.

## Project Documentation

The detailed final project report is available at:

[`docs/final_project_report.md`](docs/final_project_report.md)

The report covers:

- Project methodology and development phases.
- Dataset preprocessing.
- Model comparison and selection.
- Model interpretation.
- Threshold optimization.
- Final evaluation results.
- Customer risk segmentation.
- Limitations and future improvements.

## Limitations

- Evaluation is based on a single held-out test dataset.
- The optimized threshold produces more false positives.
- Retention recommendations are rule-based and require real-world validation.
- Feature importance and SHAP explanations describe associations rather than causal relationships.
- Further probability calibration and business impact evaluation are recommended.
- Model performance may change as customer behavior and business conditions evolve.

## Future Improvements

Potential future improvements include:

- Probability calibration.
- Retention campaign cost-benefit analysis.
- Model monitoring and periodic retraining.
- Interactive business intelligence dashboard.
- Deployment as a web application or API.
- Evaluation using new customer data.

## License

This project is distributed under the license included in this repository.

## Author

**Omar Abumazen**
**Anoud Abdulsalam**


GitHub Repository:

[Machine Learning Decision Support System](https://github.com/anoudabdulsalam/Machine-Learning-Decision-Support-System)