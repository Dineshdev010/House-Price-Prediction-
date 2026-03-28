# Project 2 — House Price Prediction 🏠

## What Is This Project?

A full machine learning pipeline that predicts house prices from 12 features
including square footage, bedrooms, neighborhood, and condition. It mirrors
the famous Kaggle "House Prices: Advanced Regression Techniques" competition
and covers the complete data science workflow — EDA, cleaning, feature
engineering, model training, and evaluation.

**Difficulty:** Intermediate
**Time:** 4–5 days
**Tools:** Python, Pandas, Seaborn, Scikit-learn
**No external dataset needed** — data is generated inside the script

---

## What Problem Does It Solve?

A real estate company wants to estimate the value of any house based on its
physical features. Instead of relying on human intuition, they want a
data-driven model that can predict price within a reasonable margin of error.

This project builds and evaluates two regression models for that task.

---

## What You Will Build

| File | Description |
|------|-------------|
| `house_eda.png` | 6-panel EDA chart showing data distributions and correlations |
| `house_model.png` | 3-panel model evaluation: Actual vs Predicted, Residuals, Feature Importance |
| `house_price_clean.csv` | Cleaned dataset with engineered features |

### EDA Panels

| Panel | Chart Type | What It Shows |
|-------|-----------|---------------|
| 1 | Histogram | Price distribution — is it skewed? |
| 2 | Scatter | Price vs square footage — linear relationship? |
| 3 | Bar chart | Average price by neighborhood |
| 4 | Box plot | Price spread by number of bedrooms |
| 5 | Heatmap | Correlation between all numeric features |
| 6 | Violin plot | Price distribution by house condition |

### Model Evaluation Panels

| Panel | Chart Type | What It Shows |
|-------|-----------|---------------|
| 1 | Scatter | Actual vs Predicted prices — closer to diagonal = better |
| 2 | Scatter | Residuals vs Predicted — should look random, not patterned |
| 3 | Bar chart | Feature importance — which inputs matter most |

---

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
python house_price.py
```

---

## Full Step-by-Step Explanation

### Step 1 — Generate the Dataset

Creates 1,500 houses where price is driven by a realistic formula:

```python
base_price = (
    sqft * 120           # main driver
    + bedrooms * 8000    # bonus per bedroom
    + bathrooms * 6000   # bonus per bathroom
    - age * 800          # older = cheaper
    + garage * 12000     # garage bonus
    + pool * 25000       # pool bonus
)
# Apply neighborhood multiplier (Waterfront = 1.6x, Rural = 0.75x)
# Apply condition multiplier (Excellent = 1.12x, Poor = 0.80x)
# Add ±12% random noise to simulate market variation
```

The script also intentionally introduces 40 NaN values to give you
cleaning practice — just like real datasets.

### Step 2 — Exploratory Data Analysis (EDA)

Before touching any model, explore the data visually:

- **Histogram:** Check if price is normally distributed. Skewness > 1 suggests
  a log transformation might help.
- **Scatter:** Is there a clear linear relationship between sqft and price?
- **Correlation heatmap:** Which features are most correlated with price?
  Which features are correlated with each other (multicollinearity)?
- **Box plot:** Do houses with more bedrooms consistently cost more?
- **Violin plot:** Does condition have a strong effect on price distribution?

```python
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
```

### Step 3 — Clean the Data

Fill NaN values with the column median (not mean — median is more robust
when data is skewed):

```python
df["age_years"].fillna(df["age_years"].median(), inplace=True)
df["sqft"].fillna(df["sqft"].median(), inplace=True)
```

Then drop any remaining rows with NaN before passing to sklearn, which
cannot handle missing values:

```python
df_model = df[features + ["price"]].dropna().copy()
```

### Step 4 — Feature Engineering

Create new columns that help the model understand the data better:

```python
df["price_per_sqft"] = df["price"] / df["sqft"]   # location efficiency
df["total_rooms"]    = df["bedrooms"] + df["bathrooms"]  # overall size
df["is_new"]         = (df["age_years"] < 5).astype(int) # recently built flag
df["luxury"]         = ((df["has_pool"] == 1) & (df["garage_cars"] == 2)).astype(int)
```

Feature engineering almost always improves model accuracy because it
encodes domain knowledge that the model cannot discover on its own.

### Step 5 — Encode Categorical Features

Sklearn models require all inputs to be numeric. Use LabelEncoder to
convert neighborhood names and condition labels to integers:

```python
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df["neighborhood_enc"] = le.fit_transform(df["neighborhood"])
df["condition_enc"]    = le.fit_transform(df["condition"])
```

### Step 6 — Scale Features and Split Data

Always split BEFORE scaling to avoid data leakage:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)  # fit on train only
X_test_s  = scaler.transform(X_test)       # apply same transform to test
```

**Why scale?** Square footage ranges from 600–5000 but has_pool is 0 or 1.
Without scaling, sqft completely dominates the model just because of its
larger numerical range — not because it is more important.

### Step 7 — Train and Evaluate Models

```python
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

lr    = LinearRegression().fit(X_train_s, y_train)
ridge = Ridge(alpha=10).fit(X_train_s, y_train)

# Evaluate on test set
y_pred = ridge.predict(X_test_s)
mae  = mean_absolute_error(y_test, y_pred)    # average dollar error
rmse = np.sqrt(mean_squared_error(y_test, y_pred))  # penalises large errors
r2   = r2_score(y_test, y_pred)              # % of variance explained
```

Then run 5-fold cross-validation for a more robust estimate:

```python
cv_scores = cross_val_score(ridge, X_train_s, y_train, cv=5, scoring="r2")
print(f"CV R2: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
```

---

## Key Concepts Explained

| Concept | Plain English |
|---------|--------------|
| `train_test_split(test_size=0.2)` | Holds out 20% of data for final evaluation — model never sees it during training |
| `StandardScaler` | Normalises features to mean=0, std=1 so no feature dominates by scale |
| `Ridge(alpha=10)` | Adds L2 penalty — shrinks large coefficients to reduce overfitting |
| `MAE` | Average dollar gap between predicted and actual price |
| `RMSE` | Like MAE but punishes large errors harder |
| `R-squared` | Proportion of price variation explained by the model (0 = useless, 1 = perfect) |
| `cross_val_score(cv=5)` | Trains and tests on 5 different data splits for a reliable estimate |
| Residual plot | Shows (actual - predicted) vs predicted — a random scatter means good model |

---

## Why Ridge Instead of Linear Regression?

Bedrooms and total_rooms are correlated with each other. This causes
multicollinearity, which inflates Linear Regression coefficients
unpredictably. Ridge Regression adds a penalty term to the loss function
that shrinks correlated coefficients and produces more stable predictions
on new data.

---

## Key Insights You Will Discover

- Square footage is consistently the most important feature
- Waterfront homes command a 50–60% price premium over suburban homes
- Age of the house has a measurable negative effect on price
- Having a pool adds roughly $25,000 in value on average
- Ridge performs similarly to Linear Regression here but is safer when
  features are correlated

---

## Bonus Challenges

1. Use the real **Ames Housing dataset** from Kaggle (80 features)
2. Try `RandomForestRegressor` — does it beat Ridge R-squared?
3. Add `PolynomialFeatures(degree=2)` and observe accuracy changes
4. Use `GridSearchCV` to find the optimal Ridge `alpha` automatically
5. Add SHAP values to explain each individual prediction visually

---

## Real Dataset

**Kaggle:** Search "House Prices: Advanced Regression Techniques"
The Ames Iowa dataset has 80 features and 1,460 houses — the benchmark
dataset for regression practice.
