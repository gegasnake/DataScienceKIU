import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.exceptions import ConvergenceWarning
import warnings

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# 1. LOAD RAW DATA

df = pd.read_csv("house_prices.csv")
print("Original shape:", df.shape)

# 2. PREPROCESSING (same logic as Task 1, minimal version)
#    - Missing values
#    - Outliers in Price
#    - Encoding
#    - Feature engineering

# 2.1 Handle missing values

# Years_Since_Renovation: if NaN -> House_Age
mask_ysr_na = df["Years_Since_Renovation"].isna()
df.loc[mask_ysr_na, "Years_Since_Renovation"] = df.loc[mask_ysr_na, "House_Age"]

# School_Rating: median
df["School_Rating"] = df["School_Rating"].fillna(df["School_Rating"].median())

# Crime_Rate: median
df["Crime_Rate"] = df["Crime_Rate"].fillna(df["Crime_Rate"].median())

# Energy_Rating: mode
df["Energy_Rating"] = df["Energy_Rating"].fillna(df["Energy_Rating"].mode()[0])

print("\nMissing values after imputation:")
print(df.isna().sum())

# 2.2 Handle outliers in Price (cap at mean + 3*std)

mean_price = df["Price"].mean()
std_price = df["Price"].std()
threshold = mean_price + 3 * std_price

num_outliers_before = (df["Price"] > threshold).sum()
print(f"\nNumber of price outliers before capping: {num_outliers_before}")

df["Price"] = np.where(df["Price"] > threshold, threshold, df["Price"])

num_outliers_after = (df["Price"] > threshold).sum()
print(f"Number of price outliers after capping: {num_outliers_after}")

# 2.3 Encode categorical variables

# Energy_Rating -> ordinal numeric
energy_map = {"A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
df["Energy_Rating_Num"] = df["Energy_Rating"].map(energy_map)

# Drop original Energy_Rating
df.drop(columns=["Energy_Rating"], inplace=True)

# One-hot encode Neighborhood & Heating_Type
df = pd.get_dummies(df, columns=["Neighborhood", "Heating_Type"], drop_first=True)

# 2.4 Feature engineering

# Price per square foot
df["Price_Per_SqFt"] = df["Price"] / df["Square_Footage"]

# Total rooms
df["Total_Rooms"] = df["Num_Bedrooms"] + df["Num_Bathrooms"]

# Is_New (Age < 5)
df["Is_New"] = (df["House_Age"] < 5).astype(int)

# Luxury_Score2 (pool + AC + big garage)
df["Luxury_Score2"] = (
    df["Has_Pool"] +
    df["Has_AC"] +
    (df["Garage_Spaces"] > 1).astype(int)
)

# Location_Score (good school, low crime)
df["Location_Score"] = df["School_Rating"] / (df["Crime_Rate"] + 1e-6)

print("\nColumns after encoding + feature engineering:")
print(len(df.columns), "columns")

# 3. DEFINE FEATURES (X) AND TARGET (y)

X = df.drop(columns=["Price", "House_ID"])
y = df["Price"]

print("\nTotal missing in X:", X.isna().sum().sum())
print("Total missing in y:", y.isna().sum())

# 4. TRAIN–TEST SPLIT (80/20, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTrain/Test split shapes:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# 5. FEATURE SCALING (NUMERICAL ONLY)

numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()

print("\nNumeric features to scale:")
print(len(numeric_features), "features")

if categorical_features:
    print("\nWARNING: Non-numeric features found:", categorical_features)

scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test_scaled[numeric_features] = scaler.transform(X_test[numeric_features])

# PART A – BASELINE MODEL: LINEAR REGRESSION
lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_train)

y_pred_train_lr = lin_reg.predict(X_train_scaled)
y_pred_test_lr = lin_reg.predict(X_test_scaled)

train_r2_lr = r2_score(y_train, y_pred_train_lr)
test_r2_lr = r2_score(y_test, y_pred_test_lr)

mae_lr = mean_absolute_error(y_test, y_pred_test_lr)
mse_lr = mean_squared_error(y_test, y_pred_test_lr)
rmse_lr = np.sqrt(mse_lr)

print("\n================ BASELINE MODEL: LINEAR REGRESSION ================")
print(f"Train R² Score: {train_r2_lr:.4f}")
print(f"Test  R² Score: {test_r2_lr:.4f}")
print(f"MAE (avg error): {mae_lr:,.2f}")
print(f"RMSE:            {rmse_lr:,.2f}")
print("==================================================================")

# ------------------------------------------------------------
# BASELINE MODEL INTERPRETATION (as comments for the report)
# ------------------------------------------------------------
# Baseline Linear Regression Model:
#
# • Train R² = train_r2_lr
# • Test R²  = test_r2_lr
#     - The R² score shows how much of the variance in house prices
#       is explained by the model (closer to 1 is better).
#     - A value above 0.70 is generally considered good for this problem.
#
# • Overfitting:
#     - If Train R² >> Test R², the model is overfitting.
#     - Compare train_r2_lr and test_r2_lr to comment on overfitting.
#
# • MAE:
#     - Mean Absolute Error represents the average prediction error
#       in the same units as the target (house price).
#
# • RMSE:
#     - Root Mean Squared Error penalizes larger errors more strongly
#       than MAE. Lower RMSE is better.


# ============================================================
# PART B – ADDITIONAL MODELS
# ============================================================

# ------------------------------------------------------------
# 1. RIDGE REGRESSION
# ------------------------------------------------------------

ridge = Ridge()

ridge_params = {
    "alpha": [0.1, 1, 10, 100]
}

ridge_grid = GridSearchCV(
    estimator=ridge,
    param_grid=ridge_params,
    scoring="r2",
    cv=5,
    n_jobs=-1
)

ridge_grid.fit(X_train_scaled, y_train)

best_ridge = ridge_grid.best_estimator_
best_alpha_ridge = ridge_grid.best_params_["alpha"]

y_pred_train_ridge = best_ridge.predict(X_train_scaled)
y_pred_test_ridge = best_ridge.predict(X_test_scaled)

train_r2_ridge = r2_score(y_train, y_pred_train_ridge)
r2_ridge = r2_score(y_test, y_pred_test_ridge)
mae_ridge = mean_absolute_error(y_test, y_pred_test_ridge)
mse_ridge = mean_squared_error(y_test, y_pred_test_ridge)
rmse_ridge = np.sqrt(mse_ridge)

print("\n================ RIDGE REGRESSION ========================")
print("Best alpha (CV):", best_alpha_ridge)
print(f"Train R²:  {train_r2_ridge:.4f}")
print(f"Test R²:   {r2_ridge:.4f}")
print(f"MAE:       {mae_ridge:,.2f}")
print(f"RMSE:      {rmse_ridge:,.2f}")
print("=========================================================")

# ------------------------------------------------------------
# 2. LASSO REGRESSION
# ------------------------------------------------------------

lasso = Lasso(max_iter=50000)  # increased max_iter

# Slightly adjusted alpha grid (avoid extremely tiny values if causing trouble)
lasso_params = {
    "alpha": [0.01, 0.1, 1, 10]
}

lasso_grid = GridSearchCV(
    estimator=lasso,
    param_grid=lasso_params,
    scoring="r2",
    cv=5,
    n_jobs=-1
)

lasso_grid.fit(X_train_scaled, y_train)

best_lasso = lasso_grid.best_estimator_
best_alpha_lasso = lasso_grid.best_params_["alpha"]

y_pred_train_lasso = best_lasso.predict(X_train_scaled)
y_pred_test_lasso = best_lasso.predict(X_test_scaled)

train_r2_lasso = r2_score(y_train, y_pred_train_lasso)
r2_lasso = r2_score(y_test, y_pred_test_lasso)
mae_lasso = mean_absolute_error(y_test, y_pred_test_lasso)
mse_lasso = mean_squared_error(y_test, y_pred_test_lasso)
rmse_lasso = np.sqrt(mse_lasso)

# Check which features have zero coefficients (feature selection)
coef_series = pd.Series(
    best_lasso.coef_,
    index=X_train_scaled.columns
)

num_zero = (coef_series == 0).sum()
num_total = len(coef_series)

print("\n================ LASSO REGRESSION ========================")
print("Best alpha (CV):", best_alpha_lasso)
print(f"Train R²:   {train_r2_lasso:.4f}")
print(f"Test R²:    {r2_lasso:.4f}")
print(f"MAE:        {mae_lasso:,.2f}")
print(f"RMSE:       {rmse_lasso:,.2f}")
print(f"Zero coefficients: {num_zero} / {num_total}")
print("Some features with zero coefficients:")
print(coef_series[coef_series == 0].head())
print("=========================================================")


# ------------------------------------------------------------
# 3. DECISION TREE REGRESSOR
# ------------------------------------------------------------

# 3.1 Tree with max_depth=5 (to prevent overfitting)
dtree_5 = DecisionTreeRegressor(max_depth=5, random_state=42)
dtree_5.fit(X_train_scaled, y_train)

y_pred_train_dtree5 = dtree_5.predict(X_train_scaled)
y_pred_test_dtree5 = dtree_5.predict(X_test_scaled)

train_r2_dtree5 = r2_score(y_train, y_pred_train_dtree5)
r2_dtree5 = r2_score(y_test, y_pred_test_dtree5)
mae_dtree5 = mean_absolute_error(y_test, y_pred_test_dtree5)
mse_dtree5 = mean_squared_error(y_test, y_pred_test_dtree5)
rmse_dtree5 = np.sqrt(mse_dtree5)

print("\n========== DECISION TREE (max_depth=5) ===================")
print(f"Train R²:  {train_r2_dtree5:.4f}")
print(f"Test R²:   {r2_dtree5:.4f}")
print(f"MAE:       {mae_dtree5:,.2f}")
print(f"RMSE:      {rmse_dtree5:,.2f}")
print("=========================================================")

# 3.2 Unrestricted tree (no max_depth)
dtree_full = DecisionTreeRegressor(random_state=42)
dtree_full.fit(X_train_scaled, y_train)

y_pred_train_dtree_full = dtree_full.predict(X_train_scaled)
y_pred_test_dtree_full = dtree_full.predict(X_test_scaled)

train_r2_dtree_full = r2_score(y_train, y_pred_train_dtree_full)
r2_dtree_full = r2_score(y_test, y_pred_test_dtree_full)
mae_dtree_full = mean_absolute_error(y_test, y_pred_test_dtree_full)
mse_dtree_full = mean_squared_error(y_test, y_pred_test_dtree_full)
rmse_dtree_full = np.sqrt(mse_dtree_full)

print("\n========== DECISION TREE (no max_depth) =================")
print(f"Train R²:  {train_r2_dtree_full:.4f}")
print(f"Test R²:   {r2_dtree_full:.4f}")
print(f"MAE:       {mae_dtree_full:,.2f}")
print(f"RMSE:      {rmse_dtree_full:,.2f}")
print("=========================================================")
print("Compare max_depth=5 vs full tree to discuss overfitting.")

# ------------------------------------------------------------
# 4. RANDOM FOREST REGRESSOR (BONUS)
# ------------------------------------------------------------

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_scaled, y_train)

y_pred_train_rf = rf.predict(X_train_scaled)
y_pred_test_rf = rf.predict(X_test_scaled)

train_r2_rf = r2_score(y_train, y_pred_train_rf)
r2_rf = r2_score(y_test, y_pred_test_rf)
mae_rf = mean_absolute_error(y_test, y_pred_test_rf)
mse_rf = mean_squared_error(y_test, y_pred_test_rf)
rmse_rf = np.sqrt(mse_rf)

print("\n================ RANDOM FOREST (BONUS) ===================")
print(f"Train R²:  {train_r2_rf:.4f}")
print(f"Test R²:   {r2_rf:.4f}")
print(f"MAE:       {mae_rf:,.2f}")
print(f"RMSE:      {rmse_rf:,.2f}")
print("=========================================================")

# Feature importance
importances = pd.Series(rf.feature_importances_, index=X_train_scaled.columns)
print("\nTop 15 feature importances (Random Forest):")
print(importances.sort_values(ascending=False).head(15))

# ============================================================
# PART C – CROSS-VALIDATION & MODEL COMPARISON
# ============================================================

results = []

def cv_r2_scores(estimator, X, y, cv=5):
    scores = cross_val_score(estimator, X, y, cv=cv, scoring="r2")
    return scores.mean(), scores.std()

# 1) Linear Regression
cv_mean_lr, cv_std_lr = cv_r2_scores(LinearRegression(), X_train_scaled, y_train)
results.append({
    "Model": "Linear Regression",
    "Train_R2": train_r2_lr,
    "Test_R2": test_r2_lr,
    "CV_Mean_R2": cv_mean_lr,
    "CV_Std_R2": cv_std_lr,
    "MAE": mae_lr,
    "RMSE": rmse_lr,
})

# 2) Ridge (best alpha)
cv_mean_ridge, cv_std_ridge = cv_r2_scores(Ridge(alpha=best_alpha_ridge), X_train_scaled, y_train)
results.append({
    "Model": "Ridge",
    "Train_R2": train_r2_ridge,
    "Test_R2": r2_ridge,
    "CV_Mean_R2": cv_mean_ridge,
    "CV_Std_R2": cv_std_ridge,
    "MAE": mae_ridge,
    "RMSE": rmse_ridge,
})

# 3) Lasso (best alpha)
cv_mean_lasso, cv_std_lasso = cv_r2_scores(Lasso(alpha=best_alpha_lasso, max_iter=50000), X_train_scaled, y_train)
results.append({
    "Model": "Lasso",
    "Train_R2": train_r2_lasso,
    "Test_R2": r2_lasso,
    "CV_Mean_R2": cv_mean_lasso,
    "CV_Std_R2": cv_std_lasso,
    "MAE": mae_lasso,
    "RMSE": rmse_lasso,
})

# 4) Decision Tree (max_depth=5)
cv_mean_dtree5, cv_std_dtree5 = cv_r2_scores(DecisionTreeRegressor(max_depth=5, random_state=42),
                                             X_train_scaled, y_train)
results.append({
    "Model": "Decision Tree (max_depth=5)",
    "Train_R2": train_r2_dtree5,
    "Test_R2": r2_dtree5,
    "CV_Mean_R2": cv_mean_dtree5,
    "CV_Std_R2": cv_std_dtree5,
    "MAE": mae_dtree5,
    "RMSE": rmse_dtree5,
})

# 5) Decision Tree (full)
cv_mean_dtree_full, cv_std_dtree_full = cv_r2_scores(DecisionTreeRegressor(random_state=42),
                                                     X_train_scaled, y_train)
results.append({
    "Model": "Decision Tree (full)",
    "Train_R2": train_r2_dtree_full,
    "Test_R2": r2_dtree_full,
    "CV_Mean_R2": cv_mean_dtree_full,
    "CV_Std_R2": cv_std_dtree_full,
    "MAE": mae_dtree_full,
    "RMSE": rmse_dtree_full,
})

# 6) Random Forest (bonus)
cv_mean_rf, cv_std_rf = cv_r2_scores(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
                                     X_train_scaled, y_train)
results.append({
    "Model": "Random Forest",
    "Train_R2": train_r2_rf,
    "Test_R2": r2_rf,
    "CV_Mean_R2": cv_mean_rf,
    "CV_Std_R2": cv_std_rf,
    "MAE": mae_rf,
    "RMSE": rmse_rf,
})

results_df = pd.DataFrame(results).set_index("Model")

print("\n================ MODEL COMPARISON TABLE ==================")
print(results_df.sort_values("Test_R2", ascending=False))
print("==========================================================")
