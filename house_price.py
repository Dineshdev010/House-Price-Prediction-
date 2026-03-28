"""
PROJECT 2: House Price Prediction  (EDA + Machine Learning)
============================================================
Tools  : Python, Pandas, Seaborn, Scikit-learn
Dataset: Synthetic housing data (generated here — no download needed)
Run    : python house_price.py

What this project covers:
  - Exploratory Data Analysis (EDA)
  - Correlation heatmap
  - Feature engineering
  - Linear Regression & Ridge Regression
  - Model evaluation: MAE, RMSE, R²
  - Actual vs Predicted plot
  - Feature importance chart
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette="deep")
DARK = "#2c3e50"

print("=" * 55)
print("  PROJECT 2: House Price Prediction")
print("=" * 55)

# ═══════════════════════════════════════════════════════════════
# STEP 1 — Generate synthetic housing dataset
# ═══════════════════════════════════════════════════════════════
print("\n[1/7] Generating housing dataset...")

np.random.seed(42)
N = 1500

neighborhoods = ["Downtown", "Suburbs", "Rural", "Waterfront", "Midtown"]
neigh_premium = {"Downtown": 1.3, "Suburbs": 1.0, "Rural": 0.75,
                 "Waterfront": 1.6, "Midtown": 1.15}

sqft       = np.random.randint(600, 5000, N)
bedrooms   = np.random.randint(1, 7, N)
bathrooms  = np.clip(np.random.randint(1, 5, N), 1, bedrooms)
age        = np.random.randint(0, 60, N)
garage     = np.random.choice([0, 1, 2], N, p=[0.2, 0.5, 0.3])
pool       = np.random.choice([0, 1], N, p=[0.8, 0.2])
floors     = np.random.choice([1, 2, 3], N, p=[0.5, 0.35, 0.15])
neigh      = np.random.choice(neighborhoods, N)
condition  = np.random.choice(["Poor", "Fair", "Good", "Excellent"], N,
                               p=[0.05, 0.2, 0.55, 0.2])
cond_mult  = {"Poor": 0.8, "Fair": 0.92, "Good": 1.0, "Excellent": 1.12}

base_price = (
    sqft * 120
    + bedrooms * 8000
    + bathrooms * 6000
    - age * 800
    + garage * 12000
    + pool * 25000
    + floors * 5000
)
price = np.array([
    base_price[i]
    * neigh_premium[neigh[i]]
    * cond_mult[condition[i]]
    * np.random.uniform(0.88, 1.12)
    for i in range(N)
]).round(-2)

df = pd.DataFrame({
    "price":        price,
    "sqft":         sqft,
    "bedrooms":     bedrooms,
    "bathrooms":    bathrooms,
    "age_years":    age,
    "garage_cars":  garage,
    "has_pool":     pool,
    "floors":       floors,
    "neighborhood": neigh,
    "condition":    condition,
})

# Add a few nulls to practice cleaning
null_idx = np.random.choice(N, 40, replace=False)
df.loc[null_idx[:20], "age_years"] = np.nan
df.loc[null_idx[20:], "sqft"]      = np.nan

print(f"   Dataset shape  : {df.shape}")
print(f"   Price range    : ${df['price'].min():,.0f} – ${df['price'].max():,.0f}")
print(f"   Median price   : ${df['price'].median():,.0f}")

# ═══════════════════════════════════════════════════════════════
# STEP 2 — EDA
# ═══════════════════════════════════════════════════════════════
print("\n[2/7] Exploratory Data Analysis...")

print(f"\n   Null values:\n{df.isnull().sum()[df.isnull().sum()>0].to_string()}")
print(f"\n   Descriptive stats (price):")
print(f"   Mean   : ${df['price'].mean():,.0f}")
print(f"   Std    : ${df['price'].std():,.0f}")
print(f"   Skew   : {df['price'].skew():.2f}")

# ═══════════════════════════════════════════════════════════════
# STEP 3 — Data cleaning & feature engineering
# ═══════════════════════════════════════════════════════════════
print("\n[3/7] Cleaning & feature engineering...")

df["age_years"].fillna(df["age_years"].median(), inplace=True)
df["sqft"].fillna(df["sqft"].median(), inplace=True)

# New features
df["price_per_sqft"]  = (df["price"] / df["sqft"]).round(2)
df["total_rooms"]     = df["bedrooms"] + df["bathrooms"]
df["is_new"]          = (df["age_years"] < 5).astype(int)
df["luxury"]          = ((df["has_pool"] == 1) & (df["garage_cars"] == 2)).astype(int)

# Encode categoricals
le_neigh = LabelEncoder()
le_cond  = LabelEncoder()
df["neighborhood_enc"] = le_neigh.fit_transform(df["neighborhood"])
df["condition_enc"]    = le_cond.fit_transform(df["condition"])

df["price_per_sqft"].fillna(df["price_per_sqft"].median(), inplace=True)
print(f"   Nulls after cleaning : {df.isnull().sum().sum()}")
print(f"   Features created     : price_per_sqft, total_rooms, is_new, luxury")

# ═══════════════════════════════════════════════════════════════
# STEP 4 — Visualizations (EDA plots)
# ═══════════════════════════════════════════════════════════════
print("\n[4/7] Creating EDA plots...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("House Price EDA", fontsize=18, fontweight="bold", color=DARK)
plt.subplots_adjust(hspace=0.4, wspace=0.35)

# 1. Price distribution
axes[0,0].hist(df["price"] / 1000, bins=40, color="#3498db", edgecolor="white", alpha=0.8)
axes[0,0].set_xlabel("Price ($K)")
axes[0,0].set_ylabel("Count")
axes[0,0].set_title("Price Distribution")

# 2. Price vs SqFt scatter
axes[0,1].scatter(df["sqft"], df["price"] / 1000, alpha=0.3, color="#2ecc71", s=15)
axes[0,1].set_xlabel("Square Footage")
axes[0,1].set_ylabel("Price ($K)")
axes[0,1].set_title("Price vs Square Footage")

# 3. Avg price by neighborhood
neigh_avg = df.groupby("neighborhood")["price"].mean().sort_values(ascending=False)
axes[0,2].bar(neigh_avg.index, neigh_avg.values / 1000,
              color=["#e74c3c","#f39c12","#3498db","#2ecc71","#9b59b6"])
axes[0,2].set_ylabel("Avg Price ($K)")
axes[0,2].set_title("Avg Price by Neighborhood")
axes[0,2].tick_params(axis="x", rotation=15)

# 4. Bedrooms boxplot
df.boxplot(column="price", by="bedrooms", ax=axes[1,0],
           patch_artist=True,
           boxprops=dict(facecolor="#3498db", alpha=0.6))
axes[1,0].set_xlabel("Bedrooms")
axes[1,0].set_ylabel("Price ($)")
axes[1,0].set_title("Price by Bedrooms")
plt.sca(axes[1,0])
plt.title("Price by Bedrooms")

# 5. Correlation heatmap
num_cols = ["price","sqft","bedrooms","bathrooms","age_years",
            "garage_cars","has_pool","floors","total_rooms"]
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=axes[1,1], annot=True, fmt=".2f",
            cmap="coolwarm", center=0, linewidths=0.5,
            annot_kws={"size": 7})
axes[1,1].set_title("Correlation Heatmap")

# 6. Condition violin
sns.violinplot(data=df, x="condition", y="price",
               order=["Poor","Fair","Good","Excellent"],
               palette="Set2", ax=axes[1,2])
axes[1,2].set_title("Price by Condition")
axes[1,2].set_ylabel("Price ($)")

plt.savefig("house_eda.png", dpi=130, bbox_inches="tight")
print("   Saved → house_eda.png")

# ═══════════════════════════════════════════════════════════════
# STEP 5 — Model training
# ═══════════════════════════════════════════════════════════════
print("\n[5/7] Training models...")

features = ["sqft","bedrooms","bathrooms","age_years","garage_cars",
            "has_pool","floors","neighborhood_enc","condition_enc",
            "total_rooms","is_new","luxury"]

df_model = df[features + ["price"]].dropna().copy()
X = df_model[features]
y = df_model["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler  = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train_s, y_train)
y_pred_lr = lr.predict(X_test_s)

# Ridge Regression
ridge = Ridge(alpha=10)
ridge.fit(X_train_s, y_train)
y_pred_ridge = ridge.predict(X_test_s)

def evaluate(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"\n   {name}:")
    print(f"     MAE  : ${mae:,.0f}")
    print(f"     RMSE : ${rmse:,.0f}")
    print(f"     R²   : {r2:.4f}")
    return mae, rmse, r2

mae_lr,  rmse_lr,  r2_lr  = evaluate("Linear Regression", y_test, y_pred_lr)
mae_rid, rmse_rid, r2_rid = evaluate("Ridge Regression",  y_test, y_pred_ridge)

# Cross-validation
cv_scores = cross_val_score(ridge, X_train_s, y_train, cv=5, scoring="r2")
print(f"\n   Ridge CV R² : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ═══════════════════════════════════════════════════════════════
# STEP 6 — Model visualizations
# ═══════════════════════════════════════════════════════════════
print("\n[6/7] Creating model plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Model Evaluation — House Price Prediction",
             fontsize=15, fontweight="bold", color=DARK)

# Actual vs Predicted
axes[0].scatter(y_test / 1000, y_pred_ridge / 1000,
                alpha=0.4, color="#3498db", s=15)
mn = min(y_test.min(), y_pred_ridge.min()) / 1000
mx = max(y_test.max(), y_pred_ridge.max()) / 1000
axes[0].plot([mn, mx], [mn, mx], "r--", linewidth=2, label="Perfect fit")
axes[0].set_xlabel("Actual Price ($K)")
axes[0].set_ylabel("Predicted Price ($K)")
axes[0].set_title("Actual vs Predicted (Ridge)")
axes[0].legend()

# Residuals
residuals = y_test - y_pred_ridge
axes[1].scatter(y_pred_ridge / 1000, residuals / 1000,
                alpha=0.4, color="#e74c3c", s=15)
axes[1].axhline(0, color="black", linewidth=1.5, linestyle="--")
axes[1].set_xlabel("Predicted Price ($K)")
axes[1].set_ylabel("Residual ($K)")
axes[1].set_title("Residual Plot")

# Feature importance
coef_df = pd.DataFrame({
    "feature":     features,
    "importance":  np.abs(ridge.coef_)
}).sort_values("importance", ascending=True)

axes[2].barh(coef_df["feature"], coef_df["importance"],
             color="#9b59b6", alpha=0.8)
axes[2].set_xlabel("Absolute Coefficient")
axes[2].set_title("Feature Importance (Ridge)")

plt.tight_layout()
plt.savefig("house_model.png", dpi=130, bbox_inches="tight")
print("   Saved → house_model.png")

# ═══════════════════════════════════════════════════════════════
# STEP 7 — Insights
# ═══════════════════════════════════════════════════════════════
print("\n[7/7] Key Insights:")
top_feat = coef_df.iloc[-1]["feature"]
print(f"   Best model     : Ridge Regression (R² = {r2_rid:.4f})")
print(f"   Most important : {top_feat}")
print(f"   Avg error      : ±${mae_rid:,.0f} per prediction")
waterfront_avg = df[df["neighborhood"]=="Waterfront"]["price"].mean()
suburb_avg     = df[df["neighborhood"]=="Suburbs"]["price"].mean()
print(f"   Waterfront premium : +{((waterfront_avg/suburb_avg)-1)*100:.0f}% vs Suburbs")

df.to_csv("house_price_clean.csv", index=False)
print("\n   Saved → house_price_clean.csv")
print("\n✅ Project 2 complete!")
plt.show()
