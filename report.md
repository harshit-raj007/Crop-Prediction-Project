# Internship Report: Crop Production Prediction in India

## 1. Project Overview

**Title:** Agriculture Crop Production Prediction in India Using Machine Learning

**Objective:** To build a production-ready machine learning pipeline that predicts crop production (in tonnes) based on agricultural features such as state, district, crop type, season, year, and cultivated area.

**Domain:** Agriculture / Agri-Tech

**Dataset:** Indian crop production data spanning 19 years (1997–2015) across 33 states and union territories, 646 districts, 124 crop types, and 6 growing seasons.

---

## 2. Dataset Description

| Property | Value |
|---|---|
| Rows | 246,091 |
| Columns | 7 |
| File Size | 15.3 MB |
| Missing Values (Production) | 3,730 (1.5%) |
| Duplicate Rows | 0 |
| Target Variable | Production |
| Problem Type | Regression |

### Column Details

| Column | Type | Unique Values |
|---|---|---|
| State_Name | Categorical | 33 |
| District_Name | Categorical | 646 |
| Crop_Year | Numerical | 19 (1997–2015) |
| Season | Categorical | 6 |
| Crop | Categorical | 124 |
| Area | Numerical | Continuous |
| Production | Numerical (Target) | Continuous |

---

## 3. Methodology

### 3.1 Data Preprocessing

1. **Loading & Inspection:** The dataset was loaded as a CSV file and column names/values were stripped of whitespace.
2. **Missing Values:** 3,730 rows with empty Production values were removed (1.5% of total).
3. **Type Conversion:** Area and Production columns were converted to float64. Crop_Year was converted to integer.
4. **Categorical Encoding:** `State_Name`, `Season`, and `Crop` were label-encoded using `sklearn.preprocessing.LabelEncoder`.
5. **Numerical Scaling:** `Area` and `Crop_Year` were standardized using `StandardScaler`.
6. **Train-Test Split:** 80/20 stratified split with `random_state=42`.

### 3.2 Exploratory Data Analysis

The following visualizations were generated:

- **Correlation Heatmap** — Relationship between numerical features
- **Distribution Plots** — Histogram and boxplot of Production and Area (log-transformed for skewness)
- **Production by Crop** — Top 15 crops by total production
- **Production by State** — Top 15 states by total production
- **Production Trend** — Year-over-year trend of total production
- **Season Distribution** — Pie chart of production by growing season

### 3.3 Machine Learning Models

Five regression algorithms were trained and compared:

| Model | Configuration |
|---|---|
| Linear Regression | Baseline (no hyperparameters) |
| Decision Tree | Default parameters |
| Random Forest | 100 estimators, max_depth=15 |
| Gradient Boosting | 100 estimators, max_depth=5, lr=0.1 |
| XGBoost | 100 estimators, max_depth=6, lr=0.1 |

### 3.4 Evaluation

All models were evaluated on the held-out test set using:

- **R² Score** (Coefficient of Determination)
- **MAE** (Mean Absolute Error)
- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **Cross-Validation R²** (3-fold)

The best model was selected automatically by highest cross-validation R² score.

### 3.5 Model Persistence

- The best model was saved as `models/best_model.pkl`
- Label encoders saved as `models/encoders.pkl`
- StandardScaler saved as `models/scaler.pkl`
- Feature column order saved as `models/feature_cols.pkl`

---

## 4. Implementation Details

### Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.10+ | Programming language |
| pandas | Data manipulation |
| scikit-learn | ML algorithms, preprocessing, metrics |
| matplotlib / seaborn | Data visualization |
| joblib | Model serialization |
| xgboost | Gradient boosting (optional) |

### Project Architecture

The project follows a modular architecture:

```
main.py          → Pipeline orchestrator
src/preprocess.py → Data loading, cleaning, encoding, scaling, splitting
src/train.py     → Model initialization, training, CV, selection
src/evaluate.py  → Metrics computation, comparison table, reports
src/predict.py   → Single/batch/interactive prediction
src/visualization.py → EDA and evaluation plot generation
src/utils.py     → Logging, directory management
```

### Code Quality

- PEP8 compliant
- Type hints on all functions
- Docstrings on all public functions
- Structured logging with timestamps
- Error handling for missing models and invalid inputs
- Reusable preprocessing components

---

## 5. Results

The model comparison and evaluation results are saved in:
- `outputs/reports/model_comparison.csv`
- `outputs/reports/evaluation_report.txt`

Visualization outputs are saved in `outputs/graphs/`.

---

## 6. How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline (preprocessing + EDA + training + evaluation)
python main.py

# Skip EDA for faster execution
python main.py --skip-eda

# Interactive prediction mode
python main.py --predict
```

---

## 7. Future Improvements

1. **Hyperparameter Tuning:** GridSearchCV or RandomizedSearchCV for optimal model parameters
2. **Feature Engineering:** Add rolling averages, lag features for time-series forecasting
3. **Deep Learning:** Experiment with neural networks for larger datasets
4. **Geospatial Analysis:** Incorporate district-level geographic features
5. **Weather Data Integration:** Add rainfall, temperature data for better predictions
6. **Web Deployment:** Create a REST API using FastAPI or Flask
7. **Explainable AI:** Add SHAP values for model interpretation

---

## 8. Conclusion

This project successfully demonstrates an end-to-end machine learning pipeline for agricultural crop production prediction. The modular design allows easy maintenance and extension. The pipeline automatically preprocesses data, trains multiple models, evaluates them rigorously, and selects the best performer — making it suitable for real-world deployment in agricultural planning and policy-making.

---

*Prepared as part of an internship project submission.*
