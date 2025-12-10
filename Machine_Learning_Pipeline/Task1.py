import matplotlib
matplotlib.use("TkAgg")  # Fix PyCharm backend issue

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import joblib

# -------------------------------------------
# 1. LOAD & EXAMINE DATA
# -------------------------------------------

# Load dataset
df = pd.read_csv("house_prices.csv")

# Basic inspection
print("Shape:", df.shape)
print("\nColumns:\n", df.columns.tolist())

print("\nInfo:")
df.info()

print("\nStatistical summary (numeric & categorical):")
print(df.describe(include="all").T)

# Missing values
print("\nMissing values per column:")
print(df.isna().sum())

# Duplicates
num_duplicates = df.duplicated().sum()
print(f"\nNumber of duplicate rows: {num_duplicates}")

# -------------------------------------------
# 2. EXPLORATORY ANALYSIS (TASK 1 – PART A)
# -------------------------------------------

# 2.1 Distribution of target variable (Price)
plt.figure(figsize=(6, 4))
plt.hist(df["Price"], bins=40)
plt.title("Price Distribution")
plt.xlabel("Price")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# 2.2 Identify numerical vs categorical features
numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = df.select_dtypes(include=["object"]).columns.tolist()

# Remove ID from both lists if present
if "House_ID" in numerical_features:
    numerical_features.remove("House_ID")
if "House_ID" in categorical_features:
    categorical_features.remove("House_ID")

print("\nNumerical features:")
print(numerical_features)

print("\nCategorical features:")
print(categorical_features)

# 2.3 Check for outliers in Price (> 3 std from mean)
mean_price = df["Price"].mean()
std_price = df["Price"].std()
outlier_threshold = mean_price + 3 * std_price

outliers = df[df["Price"] > outlier_threshold]
print(f"\nOutliers in Price (> mean + 3*std): {outliers.shape[0]} rows")
print(outliers[["House_ID", "Price"]])

# 2.4 Correlation between numerical features and Price
# Make sure we don't duplicate 'Price' in the list
corr_features = [col for col in numerical_features if col != "Price"] + ["Price"]

corr_matrix = df[corr_features].corr()
corr_with_price = corr_matrix["Price"].sort_values(ascending=False)

print("\nCorrelation of numerical features with Price:")
print(corr_with_price)

plt.figure(figsize=(10, 6))
sns.heatmap(
    corr_matrix,
    cmap="coolwarm",
    annot=False
)
plt.title("Correlation Heatmap (Numerical Features + Price)")
plt.tight_layout()
plt.show()

# -------------------------------------------
# 3. FEATURE ENGINEERING (still part of Task 1)
# -------------------------------------------

# 3.1 Total Rooms (bedrooms + bathrooms)
df["Total_Rooms"] = df["Num_Bedrooms"] + df["Num_Bathrooms"]

# 3.2 Luxury Score (pool + AC + garage presence)
df["Luxury_Score"] = (
    df["Has_Pool"] +
    df["Has_AC"] +
    (df["Garage_Spaces"] > 0).astype(int)
)

# 3.3 Age Category (bin house age)
df["Age_Category"] = pd.cut(
    df["House_Age"],
    bins=[-1, 5, 20, 50, 100],
    labels=["New", "Relatively_New", "Middle_Aged", "Old"]
)

# -------------------------------------------
# 4. TASK 1 – PART B: DATA PREPROCESSING
# -------------------------------------------

# 4.1 HANDLE MISSING VALUES

# Years_Since_Renovation:
# If missing -> fill with House_Age (non-renovated houses)
mask_ysr_na = df["Years_Since_Renovation"].isna()
df.loc[mask_ysr_na, "Years_Since_Renovation"] = df.loc[mask_ysr_na, "House_Age"]

# School_Rating: fill with median
df["School_Rating"] = df["School_Rating"].fillna(df["School_Rating"].median())

# Crime_Rate: fill with median
df["Crime_Rate"] = df["Crime_Rate"].fillna(df["Crime_Rate"].median())

# Energy_Rating: fill with mode (most frequent)
df["Energy_Rating"] = df["Energy_Rating"].fillna(df["Energy_Rating"].mode()[0])

print("\nMissing values after imputation:")
print(df.isna().sum())

# 4.2 HANDLE OUTLIERS IN PRICE
#    Rule: values > mean + 3*std
#    Approach: CAP at 3*std (keep all rows, limit extreme values)

mean_price = df["Price"].mean()
std_price = df["Price"].std()
threshold = mean_price + 3 * std_price

num_outliers_before = (df["Price"] > threshold).sum()
print(f"\nNumber of price outliers before capping: {num_outliers_before}")

# Cap price at threshold
df["Price"] = np.where(df["Price"] > threshold, threshold, df["Price"])

num_outliers_after = (df["Price"] > threshold).sum()
print(f"Number of price outliers after capping: {num_outliers_after}")

# 4.3 ENCODE CATEGORICAL VARIABLES
#    - Neighborhood: One-Hot
#    - Heating_Type: One-Hot
#    - Energy_Rating: ordinal mapping A=7,...,G=1

# Map Energy_Rating to numeric (ordinal)
energy_map = {"A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1}
df["Energy_Rating_Num"] = df["Energy_Rating"].map(energy_map)

# Drop original Energy_Rating column (keep numeric version)
df.drop(columns=["Energy_Rating"], inplace=True)

# One-hot encode Neighborhood and Heating_Type
df = pd.get_dummies(df, columns=["Neighborhood", "Heating_Type"], drop_first=True)

print("\nColumns after encoding:")
print(df.columns.tolist())

# 4.4 FEATURE SCALING
#    - Separate X and y
#    - Scale numerical features only
#    - Do NOT scale target
#    - Store scaler for later use

# Separate features and target
X = df.drop(columns=["Price", "House_ID"])
y = df["Price"]

# Identify numerical vs (remaining) categorical features
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

print("\nNumerical features to scale:")
print(numeric_features)
print("\nRemaining categorical features (if any):")
print(categorical_features)

# Apply StandardScaler to numerical features
scaler = StandardScaler()
X_scaled = X.copy()
X_scaled[numeric_features] = scaler.fit_transform(X[numeric_features])

# Save scaler for later use (Task 2/3)
joblib.dump(scaler, "scaler.pkl")

print("\nScaling complete. X_scaled shape:", X_scaled.shape)


# ============================================================
# TASK 1 – PART C: FEATURE ENGINEERING
# ============================================================

# 1. Price per square foot
df["Price_Per_SqFt"] = df["Price"] / df["Square_Footage"]

# 2. Total rooms (already created earlier but ensuring correct)
df["Total_Rooms"] = df["Num_Bedrooms"] + df["Num_Bathrooms"]

# 3. Is_New (binary indicator)
df["Is_New"] = (df["House_Age"] < 5).astype(int)

# 4. Improved luxury score (luxury amenities)
df["Luxury_Score2"] = (
    df["Has_Pool"] +
    df["Has_AC"] +
    (df["Garage_Spaces"] > 1).astype(int)
)

# 5. Location_Score (higher school rating, lower crime)
df["Location_Score"] = df["School_Rating"] / (df["Crime_Rate"] + 1e-6)

print("\nNew engineered features added:")
print(df[["Price_Per_SqFt", "Total_Rooms", "Is_New", "Luxury_Score2", "Location_Score"]].head())

# 1) Price_Per_SqFt:
#    - Formula: Price / Square_Footage
#    - Reason: Normalizes price relative to house size.
#      Helps the model understand how expensive each square foot is.
#      Very useful because large houses may appear expensive by total price
#      but may actually be cheap per square foot.

# 2) Total_Rooms:
#    - Formula: Num_Bedrooms + Num_Bathrooms
#    - Reason: Total rooms represent overall house capacity.
#      More informative than treating bedrooms and bathrooms separately.
#      More rooms usually increases house value.

# 3) Is_New:
#    - Formula: 1 if House_Age < 5 else 0
#    - Reason: Newly built houses typically sell for more.
#      Binary indicator helps the model capture the premium associated
#      with very new houses.

# 4) Luxury_Score2:
#    - Formula: Has_Pool + Has_AC + (Garage_Spaces > 1)
#    - Reason: Captures high-end amenities in one combined feature.
#      Luxury features strongly influence price, and grouping them
#      helps the model learn a single “luxury level” signal.

# 5) Location_Score:
#    - Formula: School_Rating / Crime_Rate
#    - Reason: High school quality + low crime = desirable neighborhoods.
#      This combined metric emphasizes areas with strong schools and safety,
#      both major drivers of house prices.


# ============================================================
# TASK 1 – PART D: TRAIN / TEST SPLIT
# ============================================================

from sklearn.model_selection import train_test_split

# Rebuild X and y after feature engineering
X = df.drop(columns=["Price", "House_ID"])
y = df["Price"]

# Check that all features are numeric now
print("\nFeature types after preprocessing:")
print(X.dtypes.value_counts())

# Ensure no missing values remain
print("\nMissing values in X:", X.isna().sum().sum())
print("Missing values in y:", y.isna().sum())

# Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Verify split sizes
print("\nTrain/Test split shapes:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# Verify no overlap (no leakage)
train_ids = set(X_train.index)
test_ids = set(X_test.index)
print("\nData leakage check:", len(train_ids.intersection(test_ids)))

# Final check: must be all numeric
if X_train.select_dtypes(include=["object"]).shape[1] == 0:
    print("\n✔ All features are numeric.")
else:
    print("\n❌ Non-numeric features found!")

# Final check: no missing values
print("\nMissing values in X_train:", X_train.isna().sum().sum())
print("Missing values in X_test:", X_test.isna().sum().sum())
print("Missing values in y_train:", y_train.isna().sum())
print("Missing values in y_test:", y_test.isna().sum())
