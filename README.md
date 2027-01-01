# 🎬 Box Office Revenue Prediction

A machine learning project that predicts the **domestic box office revenue** of movies using an **XGBoost Regressor**. The pipeline covers thorough data cleaning, genre vectorization, log transformation for skewed features, and evaluation using Mean Absolute Error.

---

## 📌 Repository Description

> Predicts domestic box office revenue using XGBoost — with genre bag-of-words encoding, log transformation, train-only one-hot encoding for MPAA/distributor and numeric scaling, evaluated via Mean Absolute Error on a 90/10 train-validation split.

---

## 📁 Project Structure

```
box-office-revenue-prediction/
│
├── Box Office Revenue.ipynb   # Main Jupyter Notebook
├── boxoffice.csv              # Input dataset (movie records)
└── README.md                  # Project documentation
```

---

## 📊 Dataset

The dataset (`boxoffice.csv`) contains movie-level records with financial and categorical attributes.

| Feature | Description |
|---|---|
| `title` | Movie title |
| `distributor` | Studio/distribution company |
| `domestic_revenue` | **Target variable** — domestic box office earnings |
| `opening_revenue` | Opening weekend revenue *(dropped)* |
| `world_revenue` | Worldwide revenue *(dropped)* |
| `opening_theaters` | Number of theaters at opening |
| `release_days` | Number of days in release |
| `MPAA` | Film rating (G, PG, PG-13, R, etc.) |
| `genres` | Pipe-separated genre tags |
| `budget` | Production budget *(dropped by the notebook)* |

> **Note:** `world_revenue`, `opening_revenue`, and `budget` are removed during preprocessing. The first two carry obvious revenue leakage risk; the saved missingness table reports no nulls in `budget`.

---

## ⚙️ Workflow

### 1. Data Loading
- Dataset loaded with `latin-1` encoding using `pandas`

### 2. Column Removal
- `world_revenue` and `opening_revenue` dropped (leakage risk)
- `budget` is dropped; the saved missingness table does not establish that high missingness was the reason

### 3. Missing Value Handling
- Empty or missing `MPAA`, `distributor`, and `genres`: filled with a fixed missing-category marker (no fitted statistic).
- Remaining rows with nulls: dropped via `dropna()`

### 4. Data Cleaning
- `domestic_revenue`: strip a leading currency symbol only when one is present; retain all digits of already numeric values.
- `domestic_revenue`, `opening_theaters`, `release_days`: remove comma separators, coerce to numeric, then report and remove rows with non-finite or non-positive values before `log10`.

### 5. Exploratory Data Analysis (EDA)
- **MPAA distribution**: count plot
- **Mean domestic revenue by MPAA rating**: group aggregation
- **Distribution plots**: before and after log transformation for key numeric features
- **Box plots**: outlier inspection for `domestic_revenue`, `opening_theaters`, `release_days`
- **Correlation heatmap**: correlation among numeric features and target on training rows only

### 6. Log Transformation
- `domestic_revenue`, `opening_theaters`, `release_days` transformed using `log10` to reduce right skew

### 7. Train-validation split
- 90% training / 10% validation, `random_state=22`.
- Select distributor, MPAA, genres, opening theaters and release days as inputs; exclude title and target.

### 8. Training-only feature encoding
- `CountVectorizer` learns a genre vocabulary from training rows; unseen tokens are ignored.
- `OneHotEncoder(handle_unknown='ignore')` learns distributor and rating categories from training rows, avoiding ordinal label codes.
- `StandardScaler` fits the two numeric predictors on training rows.
- A `ColumnTransformer` applies those same fitted transformations to the validation rows, without refitting.

### 9. Model Training
- **Algorithm:** `XGBRegressor`
- **Max Depth:** 3 (corrected parameter name)
- **Learning Rate:** 0.1
- **Estimators:** 500
- **Random State:** 42

### 10. Evaluation
| Split | Metric |
|---|---|
| Training | Mean Absolute Error (MAE) |
| Validation | Mean Absolute Error (MAE) |

> Since `domestic_revenue` is log-transformed, MAE values are in log₁₀ scale.

---

## 🧰 Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations and log transformation |
| `matplotlib` | Subplots and figure layout |
| `seaborn` | Distribution, box, count, and heatmap plots |
| `scikit-learn` | Preprocessing, splitting, encoding, scaling |
| `xgboost` | Gradient boosted regression model |

---

## 🚀 Getting Started

### Prerequisites

```bash
python -m pip install notebook pandas numpy matplotlib seaborn scikit-learn xgboost
```

### Run the Notebook

Clone the repository and open the notebook from its root directory. The loading cell reads the included `boxoffice.csv` using Latin-1 encoding and reports the expected path if the file is missing. Run the cells in order.

```bash
git clone https://github.com/Kris-Zar/Box-Office-Revenue.git
cd Box-Office-Revenue
jupyter notebook "Box Office Revenue.ipynb"
```


---

## 📈 Results

An earlier notebook run reported training MAE **0.1421** and held-out validation MAE **0.6250** on the log₁₀ scale (2,424 training and 270 validation rows). That run unconditionally removed the first character of each revenue value, corrupting plain numeric amounts in the bundled CSV. A parsing fix now preserves numeric values; downstream saved outputs were cleared. Rerun all cells for updated metrics. The historical numbers are not valid estimates of error on the corrected target.

**Limitations:** The historical gap suggested overfitting, but the corrected pipeline needs a fresh evaluation. The revised pipeline learns its encodings after the split; no updated XGBoost metrics are claimed. The model uses `release_days`, which may not be known before a film is released; it is not validated for pre-release forecasts. Rerun evaluation before comparing models.

---

## 🔮 Possible Improvements

- Tune hyperparameters using `GridSearchCV` or `Optuna`
- Add **R² Score** and **RMSE** for additional evaluation perspective
- Reverse log transformation on predictions for interpretable MAE in dollars
- Experiment with additional models: LightGBM, CatBoost, Ridge Regression
- Explore `opening_revenue` as a feature (careful of leakage) or add it back with proper context
- Try `TfidfVectorizer` instead of `CountVectorizer` for genre encoding

---

## Scope

This project is a learning experiment, not a validated forecasting service.
