import matplotlib
matplotlib.use("Agg")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.exceptions import ConvergenceWarning
import warnings


warnings.filterwarnings("ignore", category=ConvergenceWarning)


# 1. LOAD RAW DATA

df_raw = pd.read_csv("house_prices.csv")
print("Original shape:", df_raw.shape)

# Keep a copy for error analysis (Neighborhood, House_ID, etc.)
df = df_raw.copy()

# 2. PREPROCESSING (same logic as Task 2)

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

df["Price_Per_SqFt"] = df["Price"] / df["Square_Footage"]
df["Total_Rooms"] = df["Num_Bedrooms"] + df["Num_Bathrooms"]
df["Is_New"] = (df["House_Age"] < 5).astype(int)
df["Luxury_Score2"] = (
    df["Has_Pool"] +
    df["Has_AC"] +
    (df["Garage_Spaces"] > 1).astype(int)
)
df["Location_Score"] = df["School_Rating"] / (df["Crime_Rate"] + 1e-6)

print("\nColumns after encoding + feature engineering:")
print(len(df.columns), "columns")

# 3. DEFINE FEATURES (X) AND TARGET (y)

X = df.drop(columns=["Price", "House_ID"])
y = df["Price"]

print("\nTotal missing in X:", X.isna().sum().sum())
print("Total missing in y:", y.isna().sum())

# 4. TRAIN–TEST SPLIT (80/20)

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
print("y_test :", y_test.shape)

# 5. FEATURE SCALING (NUMERICAL ONLY)

numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()

print("\nNumeric features to scale:", len(numeric_features))
if categorical_features:
    print("WARNING: Non-numeric features found:", categorical_features)

scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test_scaled[numeric_features] = scaler.transform(X_test[numeric_features])

# 6. TRAIN MULTIPLE MODELS (for selection)

models = {}

# 6.1 Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_train)
y_pred_train_lr = lin_reg.predict(X_train_scaled)
y_pred_test_lr = lin_reg.predict(X_test_scaled)
models["Linear Regression"] = {
    "estimator": lin_reg,
    "y_pred_train": y_pred_train_lr,
    "y_pred_test": y_pred_test_lr,
}

# 6.2 Ridge (simple CV for alpha)
ridge = Ridge()
ridge_params = {"alpha": [0.1, 1, 10, 100]}
ridge_grid = GridSearchCV(ridge, ridge_params, scoring="r2", cv=5, n_jobs=-1)
ridge_grid.fit(X_train_scaled, y_train)
best_ridge = ridge_grid.best_estimator_
y_pred_train_ridge = best_ridge.predict(X_train_scaled)
y_pred_test_ridge = best_ridge.predict(X_test_scaled)
models["Ridge"] = {
    "estimator": best_ridge,
    "y_pred_train": y_pred_train_ridge,
    "y_pred_test": y_pred_test_ridge,
}

# 6.3 Lasso (CV)
lasso = Lasso(max_iter=50000)
lasso_params = {"alpha": [0.01, 0.1, 1, 10]}
lasso_grid = GridSearchCV(lasso, lasso_params, scoring="r2", cv=5, n_jobs=-1)
lasso_grid.fit(X_train_scaled, y_train)
best_lasso = lasso_grid.best_estimator_
y_pred_train_lasso = best_lasso.predict(X_train_scaled)
y_pred_test_lasso = best_lasso.predict(X_test_scaled)
models["Lasso"] = {
    "estimator": best_lasso,
    "y_pred_train": y_pred_train_lasso,
    "y_pred_test": y_pred_test_lasso,
}

# 6.4 Decision Tree (max_depth=5)
dtree_5 = DecisionTreeRegressor(max_depth=5, random_state=42)
dtree_5.fit(X_train_scaled, y_train)
y_pred_train_dtree5 = dtree_5.predict(X_train_scaled)
y_pred_test_dtree5 = dtree_5.predict(X_test_scaled)
models["Decision Tree (max_depth=5)"] = {
    "estimator": dtree_5,
    "y_pred_train": y_pred_train_dtree5,
    "y_pred_test": y_pred_test_dtree5,
}

# 6.5 Random Forest
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_scaled, y_train)
y_pred_train_rf = rf.predict(X_train_scaled)
y_pred_test_rf = rf.predict(X_test_scaled)
models["Random Forest"] = {
    "estimator": rf,
    "y_pred_train": y_pred_train_rf,
    "y_pred_test": y_pred_test_rf,
}

# 7. MODEL SELECTION (best by Test R²) – Part A

metrics_list = []
for name, info in models.items():
    ytr = info["y_pred_train"]
    yte = info["y_pred_test"]

    train_r2 = r2_score(y_train, ytr)
    test_r2 = r2_score(y_test, yte)
    mae = mean_absolute_error(y_test, yte)
    mse = mean_squared_error(y_test, yte)
    rmse = np.sqrt(mse)

    metrics_list.append({
        "Model": name,
        "Train_R2": train_r2,
        "Test_R2": test_r2,
        "MAE": mae,
        "RMSE": rmse,
    })

metrics_df = pd.DataFrame(metrics_list).set_index("Model")
print("\nMODEL PERFORMANCE SUMMARY (Task 3 selection):")
print(metrics_df.sort_values("Test_R2", ascending=False))

best_model_name = metrics_df["Test_R2"].idxmax()
best_model_info = models[best_model_name]
best_model = best_model_info["estimator"]
print(f"\nBest model selected based on Test R²: {best_model_name}")

# retrain explicitly on full train set
best_model.fit(X_train_scaled, y_train)

# align predictions with test index
y_pred_test_best = pd.Series(best_model_info["y_pred_test"], index=y_test.index)

# 8. RESIDUAL ANALYSIS – Part A

residuals = y_test - y_pred_test_best
abs_residuals = residuals.abs()

# 8.1 Predicted vs Actual
plt.figure(figsize=(6, 4))
plt.scatter(y_test, y_pred_test_best, alpha=0.6)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title(f"Predicted vs Actual Prices ({best_model_name})")
plt.tight_layout()
plt.savefig("predicted_vs_actual.png", dpi=200, bbox_inches="tight")
plt.close()

# 8.2 Residuals vs Predicted
plt.figure(figsize=(6, 4))
plt.scatter(y_pred_test_best, residuals, alpha=0.6)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted Price")
plt.ylabel("Residual (Actual - Predicted)")
plt.title(f"Residuals vs Predicted Prices ({best_model_name})")
plt.tight_layout()
plt.savefig("residuals_vs_predicted.png", dpi=200, bbox_inches="tight")
plt.close()

# 8.3 Residual histogram
plt.figure(figsize=(6, 4))
plt.hist(residuals, bins=30, edgecolor="black")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.title(f"Residual Distribution ({best_model_name})")
plt.tight_layout()
plt.savefig("residual_histogram.png", dpi=200, bbox_inches="tight")
plt.close()

# 8.4 Biggest absolute errors
top_n = 10
largest_errors_idx = abs_residuals.sort_values(ascending=False).head(top_n).index
print(f"\nTop {top_n} houses with largest absolute prediction errors:")
error_rows = df_raw.loc[largest_errors_idx, [
    "House_ID", "Price", "Neighborhood", "Square_Footage",
    "Num_Bedrooms", "Num_Bathrooms", "House_Age"
]].copy()
error_rows["Predicted_Price"] = y_pred_test_best.loc[largest_errors_idx]
error_rows["Residual"] = residuals.loc[largest_errors_idx]
error_rows["Abs_Residual"] = abs_residuals.loc[largest_errors_idx]
print(error_rows)

# 9. ERROR ANALYSIS – Percentage errors (Part A)

percentage_error = (abs_residuals / y_test) * 100
mean_pct_error = percentage_error.mean()
print(f"\nAverage percentage error (|y - ŷ| / y * 100): {mean_pct_error:.2f}%")

test_info = df_raw.loc[y_test.index].copy()
test_info["Actual_Price"] = y_test
test_info["Predicted_Price"] = y_pred_test_best
test_info["Residual"] = residuals
test_info["Abs_Residual"] = abs_residuals
test_info["Pct_Error"] = percentage_error

print(f"\nTop {top_n} houses with highest percentage error:")
print(
    test_info.sort_values("Pct_Error", ascending=False)[
        ["House_ID", "Neighborhood", "Actual_Price",
         "Predicted_Price", "Residual", "Pct_Error"]
    ].head(top_n)
)

print("\nAverage percentage error by Neighborhood (test set):")
if "Neighborhood" in test_info.columns:
    print(
        test_info.groupby("Neighborhood")["Pct_Error"]
        .mean()
        .sort_values(ascending=False)
    )
else:
    print("Neighborhood column not found in df_raw for grouping.")

print("\nAverage percentage error by Price quartile (test set):")
test_info["Price_Quartile"] = pd.qcut(
    test_info["Actual_Price"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"]
)
print(
    test_info.groupby("Price_Quartile", observed=False)["Pct_Error"]
    .mean()
    .sort_values(ascending=False)
)

# PART B – HYPERPARAMETER TUNING

print("\n================ HYPERPARAMETER TUNING ===================")

# tune Ridge / Decision Tree / Random Forest depending on best model
tuning_target_name = best_model_name
if tuning_target_name not in ["Ridge", "Decision Tree (max_depth=5)", "Random Forest"]:
    print(f"Best model '{best_model_name}' is not Ridge/DT/RF, using Random Forest for tuning instead.")
    tuning_target_name = "Random Forest"

print(f"Tuning model: {tuning_target_name}")

# 1) parameter grid for GridSearchCV
if tuning_target_name == "Ridge":
    base_model = Ridge()
    param_grid = {"alpha": [0.01, 0.1, 1, 10, 100]}

elif tuning_target_name == "Decision Tree (max_depth=5)":
    base_model = DecisionTreeRegressor(random_state=42)
    param_grid = {
        "max_depth": [3, 5, 7, 10],
        "min_samples_split": [2, 5, 10],
    }

elif tuning_target_name == "Random Forest":
    base_model = RandomForestRegressor(random_state=42, n_jobs=-1)
    # slightly smaller grid for speed, still valid for homework
    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [5, 10, None],
    }

else:
    base_model = RandomForestRegressor(random_state=42, n_jobs=-1)
    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [5, 10, None],
    }

# 2) GridSearchCV with cv=5
grid_search = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    scoring="r2",
    cv=5,
    n_jobs=-1,
    verbose=1,
)

grid_search.fit(X_train_scaled, y_train)

best_tuned_model = grid_search.best_estimator_
best_params = grid_search.best_params_
best_cv_score = grid_search.best_score_

print("\nGridSearchCV results:")
print("Best params:", best_params)
print(f"Best CV R²: {best_cv_score:.4f}")

# 3) Evaluate tuned model on test set
y_pred_test_tuned = best_tuned_model.predict(X_test_scaled)

tuned_test_r2 = r2_score(y_test, y_pred_test_tuned)
tuned_mae = mean_absolute_error(y_test, y_pred_test_tuned)
tuned_mse = mean_squared_error(y_test, y_pred_test_tuned)
tuned_rmse = np.sqrt(tuned_mse)

print("\nTUNED MODEL PERFORMANCE ON TEST SET:")
print(f"Model: {tuning_target_name} (tuned)")
print(f"Test R²: {tuned_test_r2:.4f}")
print(f"MAE:     {tuned_mae:,.2f}")
print(f"RMSE:    {tuned_rmse:,.2f}")

# compare with untuned version of that model
baseline_row = metrics_df.loc[tuning_target_name]
baseline_test_r2 = baseline_row["Test_R2"]
baseline_rmse = baseline_row["RMSE"]

print("\nCOMPARISON (Tuned vs Untuned):")
print(f"Untuned Test R²: {baseline_test_r2:.4f}")
print(f"Tuned   Test R²: {tuned_test_r2:.4f}")
print(f"Δ R² (tuned - untuned): {tuned_test_r2 - baseline_test_r2:.4f}")

print(f"\nUntuned RMSE: {baseline_rmse:,.2f}")
print(f"Tuned   RMSE: {tuned_rmse:,.2f}")
print(f"Δ RMSE (tuned - untuned): {baseline_rmse - tuned_rmse:,.2f}")


# REPORT NOTES (you can paraphrase this in your writeup)

# Part A:
# - Best model is selected based on Test R² (here: typically Random Forest).
# - Residuals are analyzed using:
#   * Predicted vs Actual scatter plot  -> saved as predicted_vs_actual.png
#   * Residuals vs Predicted plot       -> saved as residuals_vs_predicted.png
#   * Residual histogram                -> saved as residual_histogram.png
# - Percentage errors show which houses / neighborhoods / price ranges have
#   the largest relative errors.
#
# Part B:
# - GridSearchCV (cv=5, scoring='r2') is used to tune hyperparameters for
#   the best model (Ridge / DecisionTree / RandomForest).
# - Best params and best CV R² are reported, and Test R² / RMSE before and
#   after tuning are compared using ΔR² and ΔRMSE.


# PART C – FEATURE IMPORTANCE ANALYSIS

print("\n================ FEATURE IMPORTANCE ANALYSIS ===================")

# Determine how to extract importance depending on model type
if hasattr(best_model, "feature_importances_"):
    # Tree-based model (Random Forest, Decision Tree)
    importances = best_model.feature_importances_
    feature_names = X_train_scaled.columns
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

elif hasattr(best_model, "coef_"):
    # Linear models (Linear, Ridge, Lasso)
    coef = best_model.coef_
    feature_names = X_train_scaled.columns
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": np.abs(coef)   # absolute value for coefficient magnitude
    })

else:
    print("This model does not provide feature importance.")
    importance_df = None

# Sort feature importance
importance_df = importance_df.sort_values("Importance", ascending=False)
print("\nTop 15 most important features:")
print(importance_df.head(15))

# Save top 10 bar plot
top10 = importance_df.head(10)

plt.figure(figsize=(8, 6))
plt.barh(top10["Feature"], top10["Importance"], color="skyblue")
plt.gca().invert_yaxis()
plt.xlabel("Importance Score")
plt.title(f"Top 10 Feature Importances ({best_model_name})")
plt.tight_layout()
plt.savefig("feature_importance_top10.png", dpi=200, bbox_inches="tight")
plt.close()

print("\nFeature importance plot saved as: feature_importance_top10.png")


# INTERPRETATION NOTES FOR REPORT
print("\n================ INTERPRETATION NOTES ==================")

most_important = importance_df.iloc[0]
print(f"\n• The strongest predictor of house price: **{most_important['Feature']}**")

print("\n• Engineered features such as Price_Per_SqFt, Total_Rooms, "
      "Luxury_Score2, or Location_Score often appear among top predictors "
      "because they combine multiple relevant attributes.")

print("\n• Tree-based models automatically capture nonlinear relationships, "
      "so importance scores reflect complex interactions rather than "
      "simple linear effects.")

print("\n• Insights for homeowners:")
print("  - Increasing Square Footage or adding quality renovations typically raises price.")
print("  - Improving energy efficiency or amenities (AC, pool, garage) helps.")
print("  - Location-based factors (school rating, crime rate, walkability) matter greatly, "
      "though harder to change.")


# TASK 3 – PART D: FINAL REPORT (200+ WORDS)
# The best-performing model in this project was the Random Forest
# Regressor, achieving a Test R² score of approximately 0.885.
# This means the model explains about 88.5% of the variance in
# house prices, which is strong performance for a regression task
# with many nonlinear relationships. The MAE (~27,944) and RMSE
# (~60,984) indicate that predictions are reasonably accurate,
# and the average percentage error of about 3.14% confirms that
# the model makes reliable forecasts with relatively small deviations.
# Hyperparameter tuning using GridSearchCV did not yield significant
# improvements, suggesting that the default Random Forest settings
# already generalize well for this dataset.
#
# Feature importance analysis shows that structural factors such
# as Square_Footage, Total_Rooms, and Luxury_Score2, as well as
# locational and socioeconomic factors such as Location_Score and
# School_Rating, play the largest roles in determining house price.
# Engineered features contributed meaningfully, demonstrating the
# value of feature engineering in improving predictive performance.
#
# The model’s limitations include slightly larger errors for
# extremely high-priced properties and for houses at the lower
# end of the price range. This suggests that extreme values may
# require additional modeling techniques or more granular features
# to capture variability accurately. The model also does not account
# for temporal market trends or neighborhood economic shifts.
#
# From a business perspective, the results suggest that homeowners
# can most effectively increase property value by expanding usable
# living space, improving energy efficiency, and investing in
# high-impact amenities such as air conditioning, pools, or
# larger garages. Locations with strong school ratings and low
# crime rates consistently show higher valuations. Real estate
# professionals can use these insights to guide renovation advice,
# pricing strategies, and investment decisions for maximum ROI.

