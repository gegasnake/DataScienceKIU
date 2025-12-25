import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, silhouette_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA

from scipy.cluster.hierarchy import linkage, dendrogram

# Project 5 - Section 2.2
# Classification + Clustering in ONE FILE
# NOTE: This file assumes customer_data.csv exists.
# Plots are SAVED to avoid PyCharm plt.show() backend bug.

PLOTS_DIR = "plots_task2_2"
os.makedirs(PLOTS_DIR, exist_ok=True)

def savefig(name: str):
    path = os.path.join(PLOTS_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[saved] {path}")


# 0) Load
df = pd.read_csv("customer_data.csv")

TARGET = "Churned"
ID_COL = "Customer_ID"
LEAK_COL = "Churn_Risk_Score"


# Shared preprocessing (impute + drop ID/leakage)

# Missing values: numeric->median, categorical->mode
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

df_prep = df.copy()
for c in numeric_cols:
    if df_prep[c].isna().any():
        df_prep[c] = df_prep[c].fillna(df_prep[c].median())
for c in cat_cols:
    if df_prep[c].isna().any():
        df_prep[c] = df_prep[c].fillna(df_prep[c].mode(dropna=True)[0])

# Feature selection common: drop ID + leakage
df_no_id_leak = df_prep.drop(columns=[ID_COL, LEAK_COL], errors="ignore").copy()

# One-hot required categorical columns
onehot_cols = ["Gender", "Education", "Location_Type", "Membership_Type", "Payment_Method", "Favorite_Category"]


# SECTION A: Classification Approach (2.2A)

# Build X,y
if TARGET in df_no_id_leak.columns:
    X_raw = df_no_id_leak.drop(columns=[TARGET])
    y = df_no_id_leak[TARGET].astype(int)
else:
    raise ValueError("Churned column not found - classification requires TARGET.")

X = pd.get_dummies(X_raw, columns=[c for c in onehot_cols if c in X_raw.columns], drop_first=False)

# Train-test split 80/20 stratified
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scaling: fit on train only (classification requirement)
scaler_class = StandardScaler()
X_train_scaled = scaler_class.fit_transform(X_train)
X_test_scaled = scaler_class.transform(X_test)

print("=== Train/Test shapes (Classification) ===")
print("X_train:", X_train.shape, "X_test:", X_test.shape)
print("y_train mean:", y_train.mean(), "y_test mean:", y_test.mean())

# Class imbalance check (>60/40)
class_ratio = y.value_counts(normalize=True)
major = class_ratio.max()
imbalanced = (major > 0.60)
print("\n=== Class distribution ===")
print(class_ratio)
print("Imbalanced (>60/40)?", imbalanced)

def evaluate_model(name, model, Xtr, Xte, ytr, yte):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)

    # proba for ROC
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(Xte)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(Xte)
        proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    else:
        proba = None

    acc = accuracy_score(yte, pred)
    prec = precision_score(yte, pred, zero_division=0)
    rec = recall_score(yte, pred, zero_division=0)
    f1 = f1_score(yte, pred, zero_division=0)

    auc = roc_auc_score(yte, proba) if proba is not None else np.nan
    cm = confusion_matrix(yte, pred)

    print("\n" + "="*60)
    print(f"{name}")
    print("="*60)
    print("Confusion Matrix:\n", cm)
    print("\nClassification Report:\n", classification_report(yte, pred, zero_division=0))
    print(f"Accuracy={acc:.4f} Precision={prec:.4f} Recall={rec:.4f} F1={f1:.4f} ROC-AUC={auc:.4f}")

    roc_data = None
    if proba is not None:
        fpr, tpr, _ = roc_curve(yte, proba)
        roc_data = (fpr, tpr, auc)

    return {
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "ROC_AUC": auc
    }, roc_data, model

results = []
roc_curves = []

# Part A1 models
lr_base = LogisticRegression(max_iter=2000, random_state=42)
r, roc_d, fitted_lr = evaluate_model("LogisticRegression (baseline)", lr_base, X_train_scaled, X_test_scaled, y_train, y_test)
results.append(r); roc_curves.append(("LogisticRegression (baseline)", roc_d))

dt_base = DecisionTreeClassifier(max_depth=5, random_state=42)
r, roc_d, fitted_dt = evaluate_model("DecisionTree (max_depth=5, baseline)", dt_base, X_train, X_test, y_train, y_test)
results.append(r); roc_curves.append(("DecisionTree (baseline)", roc_d))

plt.figure(figsize=(18, 8))
plot_tree(fitted_dt, feature_names=X_train.columns, class_names=["0", "1"], filled=True, max_depth=3)
plt.title("Decision Tree (first 3 levels shown)")
savefig("A1_decision_tree_visual.png")

dt_importance = pd.Series(fitted_dt.feature_importances_, index=X_train.columns).sort_values(ascending=False)
plt.figure()
dt_importance.head(10).sort_values().plot(kind="barh")
plt.title("Top 10 Feature Importances - Decision Tree")
savefig("A1_dt_feature_importance_top10.png")

rf_base = RandomForestClassifier(n_estimators=100, random_state=42)
r, roc_d, fitted_rf = evaluate_model("RandomForest (100 trees, baseline)", rf_base, X_train, X_test, y_train, y_test)
results.append(r); roc_curves.append(("RandomForest (baseline)", roc_d))

rf_importance = pd.Series(fitted_rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)

gb_base = GradientBoostingClassifier(random_state=42)
r, roc_d, fitted_gb = evaluate_model("GradientBoosting (baseline)", gb_base, X_train, X_test, y_train, y_test)
results.append(r); roc_curves.append(("GradientBoosting (baseline)", roc_d))

if imbalanced:
    lr_bal = LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced")
    r, roc_d, _ = evaluate_model("LogisticRegression (balanced)", lr_bal, X_train_scaled, X_test_scaled, y_train, y_test)
    results.append(r); roc_curves.append(("LR (balanced)", roc_d))

    dt_bal = DecisionTreeClassifier(max_depth=5, random_state=42, class_weight="balanced")
    r, roc_d, _ = evaluate_model("DecisionTree (balanced)", dt_bal, X_train, X_test, y_train, y_test)
    results.append(r); roc_curves.append(("DT (balanced)", roc_d))

    rf_bal = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    r, roc_d, _ = evaluate_model("RandomForest (balanced)", rf_bal, X_train, X_test, y_train, y_test)
    results.append(r); roc_curves.append(("RF (balanced)", roc_d))
else:
    print("\n[Class Imbalance Handling] Not required (<60/40 split). Skipping balanced models.")

comparison = pd.DataFrame(results).sort_values(by="F1", ascending=False)
print("\n=== Model Comparison Table (sorted by F1) ===")
print(comparison)

# ROC plot
plt.figure()
for label, roc_d in roc_curves:
    if roc_d is None:
        continue
    fpr, tpr, auc = roc_d
    plt.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random (AUC=0.5)")
plt.title("ROC Curves - All Classification Models")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
savefig("A3_roc_curves_all_models.png")

# Best tree-based feature importance
tree_candidates = comparison[comparison["Model"].str.contains("DecisionTree|RandomForest|GradientBoosting", regex=True)]
if len(tree_candidates) > 0:
    best_tree_name = tree_candidates.iloc[0]["Model"]
    if best_tree_name.startswith("RandomForest"):
        imp = rf_importance
    elif best_tree_name.startswith("DecisionTree"):
        imp = dt_importance
    else:
        imp = pd.Series(fitted_gb.feature_importances_, index=X_train.columns).sort_values(ascending=False)

    top10 = imp.head(10)
    plt.figure()
    top10.sort_values().plot(kind="barh")
    plt.title(f"Top 10 Feature Importances - {best_tree_name}")
    savefig("A3_best_tree_feature_importance_top10.png")


# SECTION B: Clustering Approach (2.2B)

print("\n" + "="*70)
print("SECTION B: CLUSTERING APPROACH")
print("="*70)

# For clustering: remove Churned also
df_clust = df_no_id_leak.drop(columns=[TARGET], errors="ignore").copy()

# One-hot encode the same categorical columns
X_clust = pd.get_dummies(df_clust, columns=[c for c in onehot_cols if c in df_clust.columns], drop_first=False)

# Scaling: fit on entire dataset (clustering requirement)
scaler_clust = StandardScaler()
X_clust_scaled = scaler_clust.fit_transform(X_clust)

# Part B1: K-Means Clustering
# 1) Elbow (k=2..10): inertia plot
# 2) Silhouette scores (k=2..10)
# 3) Choose optimal k (we pick silhouette max; justify with elbow)

ks = range(2, 11)
inertias = []
silhouettes = []

for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_clust_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_clust_scaled, labels))

# Elbow plot
plt.figure()
plt.plot(list(ks), inertias, marker="o")
plt.title("Elbow Method (KMeans): Inertia vs k")
plt.xlabel("k")
plt.ylabel("Inertia (Within-Cluster SSE)")
savefig("B1_elbow_inertia.png")

# Silhouette plot
plt.figure()
plt.plot(list(ks), silhouettes, marker="o")
plt.title("Silhouette Scores (KMeans): score vs k")
plt.xlabel("k")
plt.ylabel("Silhouette Score")
savefig("B1_silhouette_scores.png")

best_k = int(list(ks)[int(np.argmax(silhouettes))])
print("\n[B1] Best k by silhouette:", best_k)
print("Silhouette scores:")
for k, s in zip(ks, silhouettes):
    print(f"k={k}: silhouette={s:.4f}")

# Train final KMeans
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_clust_scaled)

df_prep["Cluster_KMeans"] = cluster_labels  # store in df_prep for analysis
print("\nKMeans cluster sizes:")
print(pd.Series(cluster_labels).value_counts().sort_index())

# Part B2: Alternative clustering (Hierarchical)
# - Dendrogram
# - Same k as KMeans
# - Compare assignments (simple cross-tab)

# Dendrogram
# With 1000 points it's okay, but linkage can be a bit heavy; still usually fine.
Z = linkage(X_clust_scaled, method="ward")

plt.figure(figsize=(12, 6))
dendrogram(Z, truncate_mode="lastp", p=30)  # truncated for readability
plt.title("Hierarchical Clustering Dendrogram (truncated)")
plt.xlabel("Cluster (truncated)")
plt.ylabel("Distance")
savefig("B2_hierarchical_dendrogram_truncated.png")

agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
hier_labels = agg.fit_predict(X_clust_scaled)

df_prep["Cluster_Hierarchical"] = hier_labels

print("\n[B2] Hierarchical cluster sizes:")
print(pd.Series(hier_labels).value_counts().sort_index())

print("\n[B2] KMeans vs Hierarchical assignment crosstab:")
print(pd.crosstab(df_prep["Cluster_KMeans"], df_prep["Cluster_Hierarchical"]))

# Part B3: Cluster analysis & interpretation
# 1) Cluster Profiles (means per cluster)
# 2) PCA 2D visualization + cluster centers
# 3) Cluster naming + short descriptions + size

# Cluster profiles (numeric means)
numeric_for_profile = df_prep.select_dtypes(include=[np.number]).columns.tolist()
numeric_for_profile = [c for c in numeric_for_profile if c not in ["Cluster_KMeans", "Cluster_Hierarchical"]]

cluster_profile = df_prep.groupby("Cluster_KMeans")[numeric_for_profile].mean()
print("\n[B3] Cluster Profiles (means):")
print(cluster_profile)

# Save profile table to CSV for report
profile_path = os.path.join(PLOTS_DIR, "B3_cluster_profile_means.csv")
cluster_profile.to_csv(profile_path)
print(f"[saved] {profile_path}")

# PCA 2D visualization
pca = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(X_clust_scaled)

# Cluster centers projected to PCA space:
centers = kmeans.cluster_centers_
centers_2d = pca.transform(centers)

plt.figure(figsize=(8, 6))
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=cluster_labels, s=12)
plt.scatter(centers_2d[:, 0], centers_2d[:, 1], marker="X", s=200)
plt.title("KMeans Clusters visualized with PCA (2D) + Centers")
plt.xlabel("PC1")
plt.ylabel("PC2")
savefig("B3_pca_clusters_with_centers.png")


# Cluster naming
key_metrics = [c for c in [
    "Total_Amount_Spent", "Total_Purchases", "Avg_Order_Value",
    "Discount_Usage_Rate", "Returns_Rate", "Satisfaction_Score", "Visits_Per_Month"
] if c in df_prep.columns]

compact = df_prep.groupby("Cluster_KMeans")[key_metrics].mean()
sizes = df_prep["Cluster_KMeans"].value_counts().sort_index()
print("\n[B3] Compact cluster summary (for naming):")
print(compact)
print("\n[B3] Cluster sizes:")
print(sizes)

cluster_names = {}
for cl in sorted(df_prep["Cluster_KMeans"].unique()):
    row = compact.loc[cl] if len(key_metrics) else None
    name = f"Segment {cl}"

    if row is not None:
        spent = row.get("Total_Amount_Spent", np.nan)
        disc = row.get("Discount_Usage_Rate", np.nan)
        ret = row.get("Returns_Rate", np.nan)
        sat = row.get("Satisfaction_Score", np.nan)
        visits = row.get("Visits_Per_Month", np.nan)

        if spent == spent and spent >= compact["Total_Amount_Spent"].quantile(0.67):
            name = "High-Value Loyalists"
        if disc == disc and disc >= compact["Discount_Usage_Rate"].quantile(0.67):
            name = "Price-Sensitive Deal Seekers"
        if ret == ret and ret >= compact["Returns_Rate"].quantile(0.67):
            name = "High-Return / At-Risk Shoppers"
        if sat == sat and sat <= compact["Satisfaction_Score"].quantile(0.33):
            name = "Low-Satisfaction At-Risk"
        if visits == visits and visits >= compact["Visits_Per_Month"].quantile(0.67) and spent == spent and spent <= compact["Total_Amount_Spent"].quantile(0.33):
            name = "Browsers (High Visits, Low Spend)"

    cluster_names[cl] = name

df_prep["Cluster_Name"] = df_prep["Cluster_KMeans"].map(cluster_names)

print("\n[B3] Cluster names:")
for cl in sorted(cluster_names.keys()):
    print(f"Cluster {cl} ({sizes[cl]} customers): {cluster_names[cl]}")

# 2-3 sentence descriptions (template)
print("\n[B3] Cluster Descriptions (edit wording as you like):")
for cl in sorted(cluster_names.keys()):
    n = int(sizes[cl])
    name = cluster_names[cl]
    desc = (
        f"- **{name}** (Cluster {cl}, size={n}): "
        "Customers in this cluster share similar behavior patterns across spending, engagement, "
        "and satisfaction metrics. Use the cluster profile table to highlight what is above/below "
        "average (e.g., spend, purchase frequency, discount usage, returns, satisfaction)."
    )
    print(desc)

if TARGET in df_prep.columns:
    churn_by_cluster = df_prep.groupby("Cluster_KMeans")[TARGET].mean().sort_values(ascending=False)
    print("\n[Bonus] Churn Rate by KMeans Cluster:")
    print(churn_by_cluster)

    plt.figure()
    churn_by_cluster.plot(kind="bar")
    plt.title("Churn Rate by Cluster (KMeans)")
    plt.xlabel("Cluster")
    plt.ylabel("Churn Rate")
    savefig("B3_churn_rate_by_cluster.png")

print("\n Finished Section 2.2 (Classification + Clustering).")
print(f"Plots and tables saved in: ./{PLOTS_DIR}/")
