# Machine Learning Project: Obesity Levels and BMI Prediction

This project covers a full machine learning workflow on the UCI Obesity Levels dataset (ID 544). It runs two parallel prediction tasks using the same cleaned data, preprocessing pipeline, and 80/20 train and test split:

- **Classification:** Predict a person's obesity category (NObeyesdad, 7 classes) from their eating habits, physical activity, and basic demographics.
- **Regression:** Predict continuous Body Mass Index (BMI) using the exact same input features.

Weight and Height are left out of the input features for both tracks. Because the target categories come directly from `Weight / Height^2`, keeping them would give the models the answer instead of learning from lifestyle habits.

## Repository Structure

```text
ml-project/
├── README.md                                  
├── requirements.txt                           # Python packages
├── LICENSE                                    
├── .gitignore                                 
├── data/
│   ├── raw/
│   │   ├── ObesityDataSet_raw_and_data_sinthetic.csv
│   │   └── README.md                          # Dataset source and citation
│   └── processed/
│       └── obesity_cleaned.csv                # Cleaned data with BMI and 2 added features
├── notebooks/
│   ├── 01_eda_and_data_prep.ipynb             # EDA, data cleaning and feature creation
│   ├── 02_classification_track.ipynb          # Classification models, CV, threshold tuning, and test eval
│   ├── 03_regression_track.ipynb              # Regression models, CV and test eval
│   └── 04_interpretation_and_fairness.ipynb   # SHAP plots and Fairlearn gender audit
├── models/
│   ├── best_classification_pipeline.joblib    # Saved Random Forest classifier
│   └── best_regression_pipeline.joblib        # Saved Random Forest regressor
├── results/
│   ├── figures/                               # 8 saved charts (01 to 08)
│   └── tables/                                # 6 saved CSV result tables
└── mlruns/                                    # Local MLflow experiment logs
```

## Setup and How to Run

1. Clone the repository and create a virtual environment:

```bash
git clone https://github.com/DidoOke/ml-project.git
cd ml-project
python -m venv .venv
```

2. Activate the environment and install the dependencies:

```bash
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

3. Run the notebooks in order from 1 - 4 using Jupyter notebook in the terminal:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_data_prep.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_classification_track.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_regression_track.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_interpretation_and_fairness.ipynb
```

4. View the MLflow experiment tracking UI:

```bash
mlflow ui --backend-store-uri ./mlruns
```

Then open http://localhost:5000 in your browser to see all logged runs obesity-classification has 6 runs and obesity-regression has 7 runs

## Results Summary

### Classification (7 Obesity Classes, 5-Fold Stratified CV)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | OvR AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Selected)** | **0.8412** | **0.8440** | **0.8380** | **0.8385** | **0.9723** |
| XGBoost | 0.8358 | 0.8363 | 0.8318 | 0.8323 | 0.9680 |
| Decision Tree | 0.7286 | 0.7234 | 0.7226 | 0.7228 | 0.8388 |
| Logistic Regression (L1) | 0.5758 | 0.5605 | 0.5658 | 0.5506 | 0.8725 |
| Logistic Regression (L2) | 0.5740 | 0.5582 | 0.5640 | 0.5486 | 0.8724 |

- **Held-out test set (Random Forest):** Accuracy = 0.8421, Macro Precision = 0.8429, Macro Recall = 0.8385, Macro F1 = 0.8381, OvR AUC = 0.9741.
- **Threshold tuning:** Tuning the binary obesity probability threshold on CV predictions picked `t = 0.46` instead of `0.50`, giving an obese F1 of 0.9372 (up from 0.9362).

### Regression (Continuous BMI, 5-Fold CV)

| Model | MAE | MSE | RMSE | R2 |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (Selected)** | **1.9430** | **8.5095** | **2.9171** | **0.8662** |
| XGBoost | 1.9949 | 8.9917 | 2.9986 | 0.8586 |
| Decision Tree | 2.5942 | 15.5435 | 3.9425 | 0.7556 |
| Ridge Regression (L2) | 4.7272 | 34.1437 | 5.8433 | 0.4632 |
| Lasso Regression (L1) | 4.7201 | 34.1463 | 5.8435 | 0.4632 |
| Linear Regression (OLS) | 4.7185 | 34.1742 | 5.8459 | 0.4628 |

- **Held-out test set (Random Forest):** MAE = 1.95, MSE = 9.44, RMSE = 3.07 BMI units, R2 = 0.8599.

### Interpretability and Fairness
- **SHAP:** Vegetable intake (`FCVC`), `Age`, `Gender`, and `family_history_with_overweight` were the strongest drivers for classification. Family history, `FCVC`, `Age`, and snacking (`CAEC`) mattered most for predicting BMI.
- **Fairlearn (`Gender`):** At the default threshold (`t = 0.50`), Demographic Parity Difference is 0.0028 and Equalised Odds Difference is 0.0514. At the tuned threshold (`t = 0.46`), Demographic Parity Difference is 0.0140 and Equalised Odds Difference drops to 0.0236.

## Dataset Citation

Estimation of Obesity Levels Based On Eating Habits and Physical Condition [Dataset]. (2019). UCI Machine Learning Repository. https://doi.org/10.24432/C5H31Z.

Palechor, F. M., and de la Hoz Manotas, A. (2019). Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico. *Data in Brief*, 25, 104344. https://doi.org/10.1016/j.dib.2019.104344
