import matplotlib
matplotlib.use("TkAgg")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# Nicer default Seaborn style
sns.set(style="whitegrid")

# Load dataset
df = pd.read_csv("student_performance.csv")
print(df.head())
print(df.columns)

# ============================================================================
# PART A: Distribution Analysis (Seaborn)
# ============================================================================

# 1. DISTRIBUTION PLOT: GPA distribution
#    - sns.histplot() with kde=True
#    - Compare across Gender (or Year) using hue
#    - Title + labels

plt.figure(figsize=(8, 5))
sns.histplot(
    data=df,
    x="Current_GPA",
    hue="Gender",
    kde=True,
    stat="density",
    common_norm=False,
    bins=25,
    alpha=0.6
)
plt.title("Current GPA Distribution by Gender")
plt.xlabel("Current GPA")
plt.ylabel("Density")
plt.tight_layout()
plt.show()


# 2. VIOLIN PLOT: Final Average across Majors
#    - Show data points inside violins (inner)
#    - Use palette="Set2"
#    - Rotate x-labels

plt.figure(figsize=(10, 6))
sns.violinplot(
    data=df,
    x="Major",
    y="Final_Average",
    inner="box",
    hue="Major",
    palette="Set2",
    legend=False
)

plt.title("Final Average Distribution by Major")
plt.xlabel("Major")
plt.ylabel("Final Average (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


# 3. BOX PLOT with Seaborn:
#    - Study Hours across Academic Status
#    - sns.boxplot() with color palette
#    - Show mean marker (in addition to median)
#    - Optional swarm/strip overlay

plt.figure(figsize=(10, 6))

# Boxplot with mean marker
sns.boxplot(
    data=df,
    x="Academic_Status",
    y="Study_Hours_Per_Week",
    hue="Academic_Status",
    palette="Pastel1",
    legend=False,
    showmeans=True,
    meanprops={
        "marker": "o",
        "markerfacecolor": "black",
        "markeredgecolor": "black",
        "markersize": 5,
    },
)

sns.stripplot(
    data=df,
    x="Academic_Status",
    y="Study_Hours_Per_Week",
    color="gray",
    alpha=0.4,
    dodge=True
)

plt.title("Study Hours per Week by Academic Status")
plt.xlabel("Academic Status")
plt.ylabel("Study Hours per Week")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# ============================================================================
# PART B: Relationship Analysis (Seaborn)
# ============================================================================


# 1. CORRELATION HEATMAP
# Select only numerical columns
num_df = df.select_dtypes(include=[np.number])

# Compute correlation matrix
corr = num_df.corr()

plt.figure(figsize=(14, 10))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5,
)
plt.title("Correlation Heatmap of Numerical Variables", fontsize=16)
plt.tight_layout()
plt.show()

# Top 5 strongest correlations (absolute value, excluding 1.0 self-corr)
corr_pairs = (
    corr.abs()
    .stack()
    .reset_index()
    .rename(columns={"level_0": "Var1", "level_1": "Var2", 0: "Correlation"})
)

# Remove self-correlations
corr_pairs = corr_pairs[corr_pairs["Var1"] != corr_pairs["Var2"]]

# Sort by correlation strength
top5 = corr_pairs.sort_values(by="Correlation", ascending=False).head(5)
print("\nTop 5 strongest correlations:")
print(top5)


# 2. PAIR PLOT (scatter + KDE diagonals)
pairplot_cols = [
    "Current_GPA",
    "Study_Hours_Per_Week",
    "Attendance_Rate",
    "Sleep_Hours",
    "Previous_GPA",
]

plt.figure()
sns.pairplot(
    df[pairplot_cols + ["Major"]],
    hue="Major",                 # categorical variable for color
    diag_kind="kde",             # KDE on diagonal
    corner=False,                # full matrix
    plot_kws={"alpha": 0.6, "s": 40},
)
plt.suptitle("Pairplot of Key Academic and Lifestyle Variables", y=1.02)
plt.show()


# 3. REGRESSION PLOT (Study Hours -> Current GPA)
plt.figure(figsize=(8, 6))
ax = sns.regplot(
    data=df,
    x="Study_Hours_Per_Week",
    y="Current_GPA",
    scatter_kws={"alpha": 0.6, "s": 50},
    line_kws={"color": "red"},
)

plt.title("Regression: Study Hours vs Current GPA")
plt.xlabel("Study Hours per Week")
plt.ylabel("Current GPA")


X = df[["Study_Hours_Per_Week"]]
y = df["Current_GPA"]

model = LinearRegression()
model.fit(X, y)
r2 = model.score(X, y)

# Add R^2 text on plot
plt.text(
    0.05,
    0.95,
    f"$R^2 = {r2:.3f}$",
    transform=ax.transAxes,
    fontsize=12,
    verticalalignment="top",
    bbox=dict(facecolor="white", alpha=0.8, boxstyle="round")
)

plt.tight_layout()
plt.show()


# ============================================================================
# PART C: Categorical Analysis (Seaborn)
# ===========================================================================


# 1. COUNT PLOT: Distribution of students across Majors
#    - Sort by count (descending)
#    - Add value labels on bars
plt.figure(figsize=(10, 6))

major_order = df["Major"].value_counts().index  # sort by frequency

ax = sns.countplot(
    data=df,
    x="Major",
    order=major_order,   # sorted descending
)

plt.title("Number of Students by Major")
plt.xlabel("Major")
plt.ylabel("Number of Students")
plt.xticks(rotation=30)

# Add value labels on top of each bar
for p in ax.patches:
    count = int(p.get_height())
    ax.text(
        p.get_x() + p.get_width() / 2,
        p.get_height() + 0.5,
        str(count),
        ha="center",
        va="bottom",
        fontsize=10,
    )

plt.tight_layout()
plt.show()


# 2. GROUPED ANALYSIS: Average GPA by Major and Year
#    - sns.barplot with hue or col
#    - Error bars (confidence intervals)
plt.figure(figsize=(12, 6))

ax = sns.barplot(
    data=df,
    x="Major",
    y="Current_GPA",
    hue="Year",               # group by year within each major
    errorbar="ci",            # show confidence intervals
    capsize=0.1,
)

plt.title("Average Current GPA by Major and Year")
plt.xlabel("Major")
plt.ylabel("Average Current GPA")
plt.xticks(rotation=30)
plt.legend(title="Year", bbox_to_anchor=(1.05, 1), loc="upper left")

plt.tight_layout()
plt.show()


# 3. FACET GRID: Attendance vs GPA by Gender and Scholarship
#    - Rows: Gender
#    - Columns: Has_Scholarship
#    - Scatter: Attendance vs GPA
#    - Consistent axes across facets

g = sns.FacetGrid(
    df,
    row="Gender",
    col="Has_Scholarship",
    margin_titles=True,
    height=4,
    sharex=True,
    sharey=True,
)

g.map_dataframe(
    sns.scatterplot,
    x="Attendance_Rate",
    y="Current_GPA",
    alpha=0.6,
)

g.set_axis_labels("Attendance Rate (%)", "Current GPA")
g.set_titles(row_template="Gender: {row_name}", col_template="Scholarship: {col_name}")

g.fig.suptitle("Attendance vs GPA by Gender and Scholarship Status", fontsize=16)
g.fig.subplots_adjust(top=0.88)

plt.show()
