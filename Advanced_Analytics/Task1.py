import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =========================================================
# Project 5 - Section 2.1
# Task 1: Data Preparation & Exploratory Analysis
# Parts A + B + C merged into one file
# (Plots are SAVED to files to avoid PyCharm plt.show() backend bug)
# =========================================================

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

def savefig(name: str):
    """Save current matplotlib figure to plots/ folder and close it."""
    path = os.path.join(PLOTS_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[saved] {path}")

def iqr_outlier_summary(s: pd.Series) -> dict:
    """Return outlier count and bounds using IQR rule."""
    s = s.dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    outliers = ((s < low) | (s > high)).sum()
    return {"outliers": int(outliers), "low": float(low), "high": float(high)}

def top_corr_with_target(df_: pd.DataFrame, target: str, top_n: int = 5):
    """Top correlations (absolute) between numeric features and target."""
    num_cols = df_.select_dtypes(include=[np.number]).columns
    if target not in num_cols:
        return None
    corr = df_[num_cols].corr(numeric_only=True)[target].drop(labels=[target]).dropna()
    top = corr.reindex(corr.abs().sort_values(ascending=False).head(top_n).index)
    return top


# Task 1A: Data Loading & Initial Exploration

# 1) Load dataset
df = pd.read_csv("customer_data.csv")

# 2) Basic info: shape, columns, data types
print("=== Shape (rows, cols) ===")
print(df.shape)

print("\n=== Columns ===")
print(df.columns.tolist())

print("\n=== Data Types / Non-Null Counts (info) ===")
df.info()

# 3) Statistical summary
print("\n=== Statistical Summary (Numeric) ===")
print(df.describe())

print("\n=== Statistical Summary (Categorical/Object) ===")
print(df.describe(include="object"))

# 4) Identify missing values
print("\n=== Missing Values (count) ===")
missing_counts = df.isna().sum().sort_values(ascending=False)
print(missing_counts)

print("\n=== Missing Values (% of rows) ===")
missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
print(missing_pct)

# 5) Check class distribution (Classification case)
TARGET = "Churned"
ID_COL = "Customer_ID"

if TARGET in df.columns:
    print("\n=== Churn Distribution (counts) ===")
    churn_counts = df[TARGET].value_counts(dropna=False)
    print(churn_counts)

    print("\n=== Churn Distribution (percent) ===")
    churn_percent = df[TARGET].value_counts(normalize=True, dropna=False) * 100
    print(churn_percent)

    # Save plot instead of plt.show()
    plt.figure()
    churn_counts.plot(kind="bar")
    plt.title("Churn Distribution")
    plt.xlabel("Churned (0=No, 1=Yes)")
    plt.ylabel("Count")
    savefig("A_churn_distribution.png")

# 6) Target variable analysis:
#    - For Classification: churn distribution already shown above.
#    - For Clustering: remove 'Churned' column
df_cluster = df.drop(columns=[TARGET], errors="ignore")

print("\n=== Clustering Dataset Preview (Churned removed if existed) ===")
print("df_cluster shape:", df_cluster.shape)
print(df_cluster.head())


# Task 1B: Exploratory Data Analysis (EDA)

# Basic column lists
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

# Simple missing-value handling for EDA visuals
df_eda = df.copy()
for c in numeric_cols:
    df_eda[c] = df_eda[c].fillna(df_eda[c].median())
for c in cat_cols:
    if df_eda[c].isna().any():
        df_eda[c] = df_eda[c].fillna(df_eda[c].mode(dropna=True)[0])


# 1) Distribution Analysis
key_num = [
    "Age",
    "Annual_Income",
    "Total_Purchases",
    "Total_Amount_Spent",
    "Avg_Order_Value",
    "Days_Since_Last_Purchase",
    "Visits_Per_Month",
    "Cart_Abandonment_Rate",
    "Email_Open_Rate",
    "Satisfaction_Score",
    "NPS",
    "Returns_Rate",
    "Churn_Risk_Score",
]
key_num = [c for c in key_num if c in df_eda.columns]

dist_summary = []
for c in key_num:
    s = df_eda[c]

    # Histogram
    plt.figure()
    plt.hist(s, bins=30)
    plt.title(f"Distribution of {c}")
    plt.xlabel(c)
    plt.ylabel("Count")
    savefig(f"B1_hist_{c}.png")

    # Boxplot (outliers)
    plt.figure()
    plt.boxplot(s, vert=False)
    plt.title(f"Boxplot of {c}")
    plt.xlabel(c)
    savefig(f"B1_box_{c}.png")

    # Skew + outlier summary
    out = iqr_outlier_summary(df[c])
    dist_summary.append({
        "feature": c,
        "skew": float(df[c].dropna().skew()),
        "outliers_iqr": out["outliers"],
        "iqr_low": out["low"],
        "iqr_high": out["high"]
    })

dist_summary_df = pd.DataFrame(dist_summary).sort_values(by="outliers_iqr", ascending=False)
print("\n=== Distribution Summary (skew + IQR outliers) ===")
print(dist_summary_df)


# 2) Relationship Analysis
# Correlation matrix for numeric features
num_for_corr = df_eda.select_dtypes(include=[np.number]).columns
corr = df_eda[num_for_corr].corr(numeric_only=True)

plt.figure(figsize=(12, 10))
plt.imshow(corr, aspect="auto")
plt.title("Correlation Heatmap (Numerical Features)")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.colorbar()
savefig("B2_correlation_heatmap.png")

# Compare feature distributions between churned and active customers
if TARGET in df_eda.columns:
    compare_features = [
        "Days_Since_Last_Purchase",
        "Cart_Abandonment_Rate",
        "Email_Open_Rate",
        "Satisfaction_Score",
        "NPS",
        "Returns_Rate",
        "Total_Amount_Spent",
        "Total_Purchases",
        "Churn_Risk_Score",
    ]
    compare_features = [c for c in compare_features if c in df_eda.columns]

    for c in compare_features:
        churn0 = df_eda[df_eda[TARGET] == 0][c]
        churn1 = df_eda[df_eda[TARGET] == 1][c]

        plt.figure()
        plt.hist(churn0, bins=30, alpha=0.7, label="Active (0)")
        plt.hist(churn1, bins=30, alpha=0.7, label="Churned (1)")
        plt.title(f"{c}: Active vs Churned")
        plt.xlabel(c)
        plt.ylabel("Count")
        plt.legend()
        savefig(f"B2_compare_{c}.png")

    # Top 5 features most correlated with churn
    top5 = top_corr_with_target(df_eda, TARGET, top_n=5)
    print("\n=== Top 5 Numeric Features Correlated with Churn (abs) ===")
    print(top5)


# 3) Categorical Analysis
# Membership type distribution
if "Membership_Type" in df_eda.columns:
    counts = df_eda["Membership_Type"].value_counts()
    print("\n=== Membership_Type Distribution ===")
    print(counts)

    plt.figure()
    counts.plot(kind="bar")
    plt.title("Membership Type Distribution")
    plt.xlabel("Membership Type")
    plt.ylabel("Count")
    savefig("B3_membership_type_distribution.png")

    # Membership type vs churn rate (classification-related)
    if TARGET in df_eda.columns:
        churn_rate_by_membership = df_eda.groupby("Membership_Type")[TARGET].mean().sort_values(ascending=False)
        print("\n=== Churn Rate by Membership_Type ===")
        print(churn_rate_by_membership)

        plt.figure()
        churn_rate_by_membership.plot(kind="bar")
        plt.title("Churn Rate by Membership Type")
        plt.xlabel("Membership Type")
        plt.ylabel("Churn Rate")
        savefig("B3_churn_rate_by_membership.png")

# Engagement metrics by Favorite_Category
engagement_metrics = [
    "Visits_Per_Month",
    "Time_Per_Visit_Minutes",
    "Product_Views_Per_Visit",
    "Email_Open_Rate",
    "Cart_Abandonment_Rate",
]
engagement_metrics = [c for c in engagement_metrics if c in df_eda.columns]

if "Favorite_Category" in df_eda.columns and engagement_metrics:
    for metric in engagement_metrics:
        metric_by_cat = df_eda.groupby("Favorite_Category")[metric].mean().sort_values(ascending=False)
        print(f"\n=== Avg {metric} by Favorite_Category ===")
        print(metric_by_cat)

        plt.figure()
        metric_by_cat.plot(kind="bar")
        plt.title(f"Average {metric} by Favorite Category")
        plt.xlabel("Favorite Category")
        plt.ylabel(f"Avg {metric}")
        savefig(f"B3_avg_{metric}_by_category.png")

# Compare behavior across "segments"
behavior_cols = [
    "Total_Purchases",
    "Total_Amount_Spent",
    "Avg_Order_Value",
    "Days_Since_Last_Purchase",
    "Visits_Per_Month",
    "Cart_Abandonment_Rate",
    "Returns_Rate",
    "Satisfaction_Score",
]
behavior_cols = [c for c in behavior_cols if c in df_eda.columns]

if TARGET in df_eda.columns and behavior_cols:
    means_by_churn = df_eda.groupby(TARGET)[behavior_cols].mean()
    print("\n=== Mean Behavior Metrics by Churn Group (0 vs 1) ===")
    print(means_by_churn)


# 4) Key Insights
insights = []

mv = missing_pct[missing_pct > 0]
if len(mv) > 0:
    insights.append(f"- Missing values exist in {', '.join(mv.index.tolist())} (~{mv.iloc[0]:.1f}% each). Imputation is needed.")

if TARGET in df.columns:
    churn_rate = df[TARGET].mean() * 100
    insights.append(f"- Churn rate is {churn_rate:.1f}% (roughly balanced classes; not a severe imbalance).")

if TARGET in df_eda.columns:
    top5 = top_corr_with_target(df_eda, TARGET, top_n=5)
    if top5 is not None and len(top5) > 0:
        top_feats = ", ".join([f"{idx} (corr={val:.2f})" for idx, val in top5.items()])
        insights.append(f"- Top numeric features correlated with churn: {top_feats}.")

if "Membership_Type" in df_eda.columns and TARGET in df_eda.columns:
    churn_rate_by_membership = df_eda.groupby("Membership_Type")[TARGET].mean().sort_values(ascending=False)
    hi = churn_rate_by_membership.index[0]
    lo = churn_rate_by_membership.index[-1]
    insights.append(f"- Churn varies by membership: highest churn in {hi}, lowest in {lo} (use for targeted retention offers).")

if "Favorite_Category" in df_eda.columns and "Visits_Per_Month" in df_eda.columns:
    visits_by_cat = df_eda.groupby("Favorite_Category")["Visits_Per_Month"].mean().sort_values(ascending=False)
    insights.append(f"- Engagement differs by favorite category; highest avg visits in '{visits_by_cat.index[0]}' and lowest in '{visits_by_cat.index[-1]}'.")

print("\n=== Key Insights (3-5 bullet points) ===")
for b in insights[:5]:
    print(b)

print("\n=== Hypothesis: What might drive churn? ===")
print("- Customers who have not purchased recently (higher Days_Since_Last_Purchase),")
print("  who abandon carts more often (higher Cart_Abandonment_Rate),")
print("  and show lower satisfaction/advocacy (lower Satisfaction_Score/NPS),")
print("  are more likely to churn. Lower engagement (Email_Open_Rate / Visits_Per_Month)")
print("  may also indicate risk and can be used for early retention interventions.")


# Task 1C: Data Preprocessing (for modeling)
print("\n" + "="*70)
print("TASK 1C: DATA PREPROCESSING")
print("="*70)

# 1) Handle Missing Values
# Strategy:
#   - Numerical columns -> median imputation
#   - Categorical columns -> most frequent (mode)
# Documented in prints below.


print("\n[Preprocessing Strategy]")
print("- Numerical missing values: filled with median")
print("- Categorical missing values: filled with mode (most frequent)")

df_prep = df.copy()

# Identify numeric and categorical columns again (from original df)
numeric_cols_all = df_prep.select_dtypes(include=[np.number]).columns.tolist()
cat_cols_all = df_prep.select_dtypes(exclude=[np.number]).columns.tolist()

# Fill numeric with median
for col in numeric_cols_all:
    if df_prep[col].isna().any():
        df_prep[col] = df_prep[col].fillna(df_prep[col].median())

# Fill categorical with mode
for col in cat_cols_all:
    if df_prep[col].isna().any():
        df_prep[col] = df_prep[col].fillna(df_prep[col].mode(dropna=True)[0])

print("\nMissing values after imputation (should be 0 for all columns):")
print(df_prep.isna().sum().sort_values(ascending=False).head(10))


# 2) Feature Selection
# Requirements:
#   - Remove ID column (Customer_ID)
#   - Remove Churn_Risk_Score (data leakage - calculated from target)
#   - For Clustering: Also remove Churned column
#   - Keep all other relevant features initially

LEAK_COL = "Churn_Risk_Score"

# Classification dataset (keep target)
df_class = df_prep.drop(columns=[ID_COL, LEAK_COL], errors="ignore").copy()

# Clustering dataset (remove target too)
df_clust_prep = df_prep.drop(columns=[ID_COL, LEAK_COL, TARGET], errors="ignore").copy()

print("\n[Feature Selection]")
print("Classification df shape (target kept):", df_class.shape)
print("Clustering df shape (target removed):", df_clust_prep.shape)


# 3) Encode Categorical Variables (One-Hot)
# Required categorical columns:
# Gender, Education, Location_Type, Membership_Type, Payment_Method, Favorite_Category
# Use pd.get_dummies (simple + acceptable)

onehot_cols = [
    "Gender",
    "Education",
    "Location_Type",
    "Membership_Type",
    "Payment_Method",
    "Favorite_Category",
]
onehot_cols = [c for c in onehot_cols if c in df_class.columns or c in df_clust_prep.columns]

# Classification encoding
y = None
if TARGET in df_class.columns:
    y = df_class[TARGET].astype(int)
    X_class_raw = df_class.drop(columns=[TARGET])
else:
    X_class_raw = df_class.copy()

X_class_encoded = pd.get_dummies(X_class_raw, columns=[c for c in onehot_cols if c in X_class_raw.columns], drop_first=False)

# Clustering encoding
X_clust_encoded = pd.get_dummies(df_clust_prep, columns=[c for c in onehot_cols if c in df_clust_prep.columns], drop_first=False)

print("\n[Encoding]")
print("X_class_encoded shape:", X_class_encoded.shape)
print("X_clust_encoded shape:", X_clust_encoded.shape)


# 4) Feature Scaling: StandardScaler
# Requirements:
#   - Apply StandardScaler to all numerical features
#   - Classification: fit on train only
#   - Clustering: fit on entire dataset


# Determine numeric columns after encoding:
# In pd.get_dummies output, all columns are numeric; we still follow requirement by scaling
# only the original numeric columns that remain (not necessarily needed for dummy cols).
# For simplicity and correctness, we scale ALL columns (common approach for many models + clustering).
# If you want, you can restrict scaling to numeric-only, but dummies are numeric anyway.


# 5) Train-Test Split (Classification only)
# Requirements:
#   - Split 80/20
#   - random_state=42
#   - stratify=y

X_train = X_test = y_train = y_test = None

if y is not None:
    X_train, X_test, y_train, y_test = train_test_split(
        X_class_encoded, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler_class = StandardScaler()
    X_train_scaled = scaler_class.fit_transform(X_train)
    X_test_scaled = scaler_class.transform(X_test)

    print("\n[Train/Test Split - Classification]")
    print("X_train shape:", X_train.shape, "X_test shape:", X_test.shape)
    print("y_train mean (churn rate):", y_train.mean(), "y_test mean:", y_test.mean())
    print("Scaled arrays shapes:", X_train_scaled.shape, X_test_scaled.shape)

else:
    print("\n[Train/Test Split - Classification]")
    print("Target column not found; skipping split.")

# Clustering scaling
scaler_clust = StandardScaler()
X_clust_scaled = scaler_clust.fit_transform(X_clust_encoded)

print("\n[Clustering Scaling]")
print("X_clust_scaled shape:", X_clust_scaled.shape)

print("\n Finished Section 2.1 (Task 1 A+B+C).")
print("Outputs:")
print("- Console summaries + key insights")
print(f"- Plots saved in: ./{PLOTS_DIR}/")
print("- Prepared arrays:")
print("  Classification: X_train_scaled, X_test_scaled, y_train, y_test")
print("  Clustering: X_clust_scaled")
