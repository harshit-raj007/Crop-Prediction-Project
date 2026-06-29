# Crop Production Prediction in India

Machine Learning project to predict agricultural crop production across Indian states using historical data.

## Project Structure

```
crop-production-prediction/
├── data/
│   └── produce.csv              # Dataset (246K rows, 7 columns)
├── src/
│   ├── preprocess.py            # Data loading, cleaning, encoding, scaling
│   ├── train.py                 # Model training (5 algorithms)
│   ├── evaluate.py              # Evaluation metrics & comparison
│   ├── predict.py               # Interactive & batch prediction
│   ├── visualization.py         # EDA and evaluation plots
│   └── utils.py                 # Logging, paths, configuration
├── models/                      # Saved model, encoders, scaler
├── outputs/
│   ├── graphs/                  # Generated plots
│   ├── reports/                 # Evaluation reports
│   └── predictions/             # Prediction CSVs
├── main.py                      # Pipeline orchestrator
├── requirements.txt             # Dependencies
├── report.md                    # Detailed internship report
└── .gitignore
```

## Dataset

The dataset contains crop production data from Indian states (1997–2015) with the following columns:

| Column | Description |
|---|---|
| `State_Name` | Indian state / union territory (33 unique) |
| `District_Name` | District within the state (646 unique) |
| `Crop_Year` | Year of cultivation (1997–2015) |
| `Season` | Growing season (Kharif, Rabi, Summer, Winter, Autumn, Whole Year) |
| `Crop` | Crop name (124 unique crops) |
| `Area` | Cultivated area in hectares |
| `Production` | Crop production (target variable) |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run the full pipeline

```bash
python main.py
```

This will:
1. Preprocess the data (clean, encode, scale)
2. Generate EDA visualizations
3. Train 5 models (Linear Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost)
4. Evaluate and compare all models
5. Select and save the best model
6. Generate predictions on the test set

### Skip EDA (faster)

```bash
python main.py --skip-eda
```

### Interactive prediction

```bash
python main.py --predict
```

## Models Trained

| Model | Description |
|---|---|
| Linear Regression | Baseline model |
| Decision Tree | Simple tree-based model |
| Random Forest | Ensemble of 100 trees, max_depth=15 |
| Gradient Boosting | Sequential boosting, 100 estimators |
| XGBoost | Extreme gradient boosting (if installed) |

## Evaluation Metrics

- **R² Score** — Coefficient of determination (higher is better)
- **MAE** — Mean Absolute Error (lower is better)
- **MSE** — Mean Squared Error (lower is better)
- **RMSE** — Root Mean Squared Error (lower is better)
- **CV R²** — Cross-Validation R² Score

The best model is automatically selected based on cross-validation R².

## Requirements

- Python 3.10+
- numpy, pandas, scikit-learn
- matplotlib, seaborn
- joblib
- xgboost (optional)
