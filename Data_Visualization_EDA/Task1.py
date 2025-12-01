import matplotlib
matplotlib.use("TkAgg")  # use a GUI backend that works well outside PyCharm SciView

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# this is nicer style
plt.style.use("seaborn-v0_8")

# Loading dataset
df = pd.read_csv("student_performance.csv")
print(df.head())
print(df.columns)


# ============================================================================
# PART A: Individual Plot Types
# ============================================================================

# 1. LINE PLOT: Study Hours vs Current GPA
#    - Sort by study hours
#    - Title, labels, grid
#    - Appropriate color and line style
df_line = df.sort_values(by="Study_Hours_Per_Week")

plt.figure(figsize=(8, 5))
plt.plot(
    df_line["Study_Hours_Per_Week"],
    df_line["Current_GPA"],
    linestyle="--",
    color="tab:blue",
    marker="o",
    linewidth=1.5,
    markersize=3,
)

plt.title("Relationship Between Study Hours and Current GPA")
plt.xlabel("Study Hours per Week")
plt.ylabel("Current GPA")
plt.grid(True, linestyle=":", alpha=0.7)

plt.tight_layout()
plt.show()


# 2. SCATTER PLOT: Attendance Rate (x) vs Final Average (y), colored by Major
#    - Legend, title, labels, alpha

plt.figure(figsize=(8, 5))

majors = df["Major"].unique()

for major in majors:
    subset = df[df["Major"] == major]
    plt.scatter(
        subset["Attendance_Rate"],
        subset["Final_Average"],
        alpha=0.6,
        label=major,
    )

plt.title("Attendance Rate vs Final Average by Major")
plt.xlabel("Attendance Rate (%)")
plt.ylabel("Final Average (%)")
plt.legend(title="Major", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.grid(True, linestyle=":", alpha=0.5)

plt.tight_layout()
plt.show()


# 3. BAR CHART: Average Current GPA by Major
#    - Sort from highest to lowest
#    - Horizontal bars
#    - Value labels on each bar
gpa_by_major = (
    df.groupby("Major")["Current_GPA"]
      .mean()
      .sort_values(ascending=False)
)

plt.figure(figsize=(8, 5))
bars = plt.barh(gpa_by_major.index, gpa_by_major.values)

plt.title("Average Current GPA by Major")
plt.xlabel("Average Current GPA")
plt.ylabel("Major")

# Highest GPA at the top
plt.gca().invert_yaxis()

# Add value labels
for bar in bars:
    width = bar.get_width()
    plt.text(
        width + 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"{width:.2f}",
        va="center",
    )

plt.tight_layout()
plt.show()


# 4. HISTOGRAM: Distribution of Current GPA
#    - 20–30 bins
#    - Mean and median vertical lines
#    - Normal distribution curve overlay (bonus)
gpa_data = df["Current_GPA"].dropna()

plt.figure(figsize=(8, 5))

# Histogram
counts, bin_edges, _ = plt.hist(
    gpa_data,
    bins=25,
    edgecolor="black",
    alpha=0.7,
)

mean_gpa = gpa_data.mean()
median_gpa = gpa_data.median()
std_gpa = gpa_data.std()

# Mean and median lines
plt.axvline(
    mean_gpa,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Mean ({mean_gpa:.2f})",
)
plt.axvline(
    median_gpa,
    color="blue",
    linestyle="-.",
    linewidth=2,
    label=f"Median ({median_gpa:.2f})",
)

# Normal distribution overlay (scaled to histogram)
x = np.linspace(gpa_data.min(), gpa_data.max(), 200)
normal_pdf = (
    1 / (std_gpa * np.sqrt(2 * np.pi))
    * np.exp(-0.5 * ((x - mean_gpa) / std_gpa) ** 2)
)

# Scale to histogram height
bin_width = bin_edges[1] - bin_edges[0]
normal_pdf_scaled = normal_pdf * len(gpa_data) * bin_width

plt.plot(x, normal_pdf_scaled, linewidth=2, label="Normal Curve (scaled)")

plt.title("Distribution of Current GPA")
plt.xlabel("Current GPA")
plt.ylabel("Number of Students")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.4)

plt.tight_layout()
plt.show()


# 5. BOX PLOT: Compare 5 Course Scores Side by Side
#    - Show outliers
#    - Title and labels
#    - Rotate x-axis labels if needed
course_cols = [
    "Mathematics_Score",
    "Programming_Score",
    "Statistics_Score",
    "English_Score",
    "Science_Score",
]

plt.figure(figsize=(8, 5))

data_to_plot = [df[col].dropna() for col in course_cols]

plt.boxplot(
    data_to_plot,
    tick_labels=course_cols,  # updated name for Matplotlib 3.9+
    showmeans=True,
)

plt.title("Distribution of Course Scores")
plt.xlabel("Course")
plt.ylabel("Score")
plt.xticks(rotation=30)

plt.tight_layout()
plt.show()


# ============================================================================
# PART B: Subplots and Layout (2×2 Grid)
# ============================================================================

fig = plt.figure(figsize=(12, 10))
fig.suptitle("Student Academic Performance Overview", fontsize=16, fontweight="bold")


# Top-left: GPA distribution histogram
ax1 = fig.add_subplot(2, 2, 1)

gpa = df["Current_GPA"]
ax1.hist(gpa, bins=25, edgecolor="black", alpha=0.7)
ax1.set_title("Current GPA Distribution")
ax1.set_xlabel("GPA")
ax1.set_ylabel("Number of Students")
ax1.grid(True, linestyle=":", alpha=0.5)


# Top-right: Study Hours vs GPA (scatter)
ax2 = fig.add_subplot(2, 2, 2)

ax2.scatter(
    df["Study_Hours_Per_Week"],
    df["Current_GPA"],
    alpha=0.6,
    color="tab:blue",
    edgecolor="black",
    linewidth=0.5,
)
ax2.set_title("Study Hours vs GPA")
ax2.set_xlabel("Study Hours per Week")
ax2.set_ylabel("Current GPA")
ax2.grid(True, linestyle=":", alpha=0.5)


# Bottom-left: Average course score by Year (bar chart)
ax3 = fig.add_subplot(2, 2, 3)

# Compute mean of all 5 course scores by Year
course_cols = [
    "Mathematics_Score",
    "Programming_Score",
    "Statistics_Score",
    "English_Score",
    "Science_Score",
]

df["Average_Course_Score"] = df[course_cols].mean(axis=1)

avg_scores_by_year = df.groupby("Year")["Average_Course_Score"].mean().reindex(
    ["Freshman", "Sophomore", "Junior", "Senior"]
)

ax3.bar(avg_scores_by_year.index, avg_scores_by_year.values, color="tab:green")
ax3.set_title("Average Course Score by Year")
ax3.set_xlabel("Year Level")
ax3.set_ylabel("Average Score")
ax3.grid(True, axis="y", linestyle=":", alpha=0.5)

# Add values above bars
for i, v in enumerate(avg_scores_by_year.values):
    ax3.text(i, v + 0.5, f"{v:.1f}", ha="center")


# Bottom-right: Attendance distribution histogram
ax4 = fig.add_subplot(2, 2, 4)

attendance = df["Attendance_Rate"]
ax4.hist(attendance, bins=20, edgecolor="black", alpha=0.7, color="orange")
ax4.set_title("Attendance Rate Distribution")
ax4.set_xlabel("Attendance (%)")
ax4.set_ylabel("Number of Students")
ax4.grid(True, linestyle=":", alpha=0.5)


# Layout adjustments
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()


# ============================================================================
# PART C: Customization & Design
# ============================================================================

# 1. Custom, professional scatter plot: Study Hours vs Current GPA by Major
fig, ax = plt.subplots(figsize=(10, 6))

# Custom color palette for majors
majors = df["Major"].unique()
palette = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # gray
]
color_map = {m: palette[i % len(palette)] for i, m in enumerate(majors)}

# Scatter plot with custom colors
for major in majors:
    subset = df[df["Major"] == major]
    ax.scatter(
        subset["Study_Hours_Per_Week"],
        subset["Current_GPA"],
        alpha=0.7,
        s=50,
        label=major,
        color=color_map[major],
        edgecolor="black",
        linewidth=0.4,
    )

# Titles and labels with custom font sizes
ax.set_title("Study Hours vs Current GPA by Major", fontsize=18, fontweight="bold")
ax.set_xlabel("Study Hours per Week", fontsize=14)
ax.set_ylabel("Current GPA", fontsize=14)

# Grid & background styling
ax.grid(True, linestyle=":", alpha=0.5)
ax.set_facecolor("#f9f9f9")

# Make tick labels a bit larger
ax.tick_params(axis="both", labelsize=12)

# Legend with title
legend = ax.legend(
    title="Major",
    fontsize=10,
    title_fontsize=11,
    loc="lower right",
    frameon=True,
)
legend.get_frame().set_edgecolor("gray")
legend.get_frame().set_alpha(0.9)

# Annotations: highlight interesting points

# Example 1: Student with highest GPA
top_idx = df["Current_GPA"].idxmax()
top_row = df.loc[top_idx]

ax.annotate(
    "Top student",
    xy=(top_row["Study_Hours_Per_Week"], top_row["Current_GPA"]),
    xytext=(top_row["Study_Hours_Per_Week"] + 3, top_row["Current_GPA"] - 0.3),
    arrowprops=dict(arrowstyle="->", linewidth=1),
    fontsize=11,
    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7),
)

# Example 2: Region of low study hours
ax.annotate(
    "Low study hours\ncluster",
    xy=(5, df["Current_GPA"].mean()),
    xytext=(10, df["Current_GPA"].mean() + 0.7),
    arrowprops=dict(arrowstyle="->", linewidth=1),
    fontsize=11,
    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7),
)

# Text box with key statistics
mean_hours = df["Study_Hours_Per_Week"].mean()
mean_gpa = df["Current_GPA"].mean()
corr = df["Study_Hours_Per_Week"].corr(df["Current_GPA"])

stats_text = (
    f"Key stats:\n"
    f"• Mean study hours: {mean_hours:.1f}\n"
    f"• Mean GPA: {mean_gpa:.2f}\n"
    f"• Corr(Study Hours, GPA): {corr:.2f}"
)

ax.text(
    0.02,
    0.98,
    stats_text,
    transform=ax.transAxes,
    fontsize=11,
    va="top",
    ha="left",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="gray"),
)

plt.tight_layout()

# Save as high-quality PNG (300 DPI)
plt.savefig("custom_study_hours_vs_gpa.png", dpi=300)
plt.show()


# 2. Another plot to demonstrate plt.savefig: GPA Distribution Histogram

plt.figure(figsize=(8, 5))

gpa_data = df["Current_GPA"].dropna()
counts, bins, _ = plt.hist(
    gpa_data,
    bins=25,
    edgecolor="black",
    alpha=0.7,
)

mean_gpa = gpa_data.mean()
median_gpa = gpa_data.median()
std_gpa = gpa_data.std()

plt.axvline(mean_gpa, color="red", linestyle="--", linewidth=2, label=f"Mean ({mean_gpa:.2f})")
plt.axvline(median_gpa, color="blue", linestyle="-.", linewidth=2, label=f"Median ({median_gpa:.2f})")

# Optional normal curve overlay
x = np.linspace(gpa_data.min(), gpa_data.max(), 200)
normal_pdf = (1 / (std_gpa * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean_gpa) / std_gpa) ** 2)
bin_width = bins[1] - bins[0]
normal_pdf_scaled = normal_pdf * len(gpa_data) * bin_width
plt.plot(x, normal_pdf_scaled, linewidth=2, label="Normal Curve (scaled)")

plt.title("Distribution of Current GPA")
plt.xlabel("Current GPA")
plt.ylabel("Number of Students")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.4)

plt.tight_layout()
plt.savefig("gpa_distribution_histogram.png", dpi=300)
plt.show()
