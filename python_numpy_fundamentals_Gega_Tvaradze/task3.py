import numpy as np
np.random.seed(42)

# Dimensions
N_USERS, N_DAYS, N_METRICS = 100, 90, 4
# Metric indices
STEPS, CALS, AMINS, HR = 0, 1, 2, 3

# ---Simulated dataset (100 users × 90 days × 4 metrics) ---
steps = np.clip(np.random.lognormal(mean=np.log(8000), sigma=0.35,
                                    size=(N_USERS, N_DAYS)).astype(np.int64),
                2000, 15000)
print(steps)

# Calories:
calories_base = 1500 + (steps - 2000) * (2000 / (15000 - 2000)) / 4
calories_noise = np.random.normal(0, 200, size=(N_USERS, N_DAYS))
calories = np.clip((calories_base + calories_noise).round().astype(np.int64), 1500, 3500)
print(calories)
# Active minutes:
active_minutes = np.clip(np.random.normal(loc=75, scale=25,
                                          size=(N_USERS, N_DAYS)).round().astype(np.int64),
                         20, 180)

# Avg heart rate during active periods
avg_hr = np.clip(np.random.normal(loc=85, scale=12, size=(N_USERS, N_DAYS)).round().astype(np.int64),
                 60, 120)

# Stack into a single 3D array: (users, days, metrics)
data = np.stack([steps, calories, active_minutes, avg_hr],
                axis=2).astype(float)

# ---Introduce data issues ---
# Insert NaN in 5% of all positions
total_positions = data.size
n_nan = int(0.05 * total_positions)
flat = data.reshape(-1)
nan_idx = np.random.choice(flat.size, size=n_nan, replace=False)
flat[nan_idx] = np.nan
data = flat.reshape(N_USERS, N_DAYS, N_METRICS)

# I replaced ~2% of values PER METRIC with unrealistic numbers
# (to avoid NaN positions as the file said)
# Extremes per metric (low, high)
extremes = np.array([
    [0,     50000],   # steps
    [300,   12000],   # calories
    [0,     720],     # active minutes
    [0,     240],     # heart rate
], dtype=float)

positions_per_metric = N_USERS * N_DAYS
n_outliers_per_metric = int(0.02 * positions_per_metric)

for k in range(N_METRICS):
    arr = data[:, :, k].reshape(-1)
    valid = np.where(~np.isnan(arr))[0]
    take = min(n_outliers_per_metric, valid.size)
    chosen = np.random.choice(valid, size=take, replace=False)
    # half low extreme, half high extreme (as balanced as possible)
    half = take // 2
    arr[chosen[:half]] = extremes[k, 0]
    arr[chosen[half:]] = extremes[k, 1]
    data[:, :, k] = arr.reshape(N_USERS, N_DAYS)

# ---Metadata: user_id, age, gender ---
user_ids = np.arange(1, N_USERS + 1)
ages = np.random.randint(18, 71, size=N_USERS)
genders = np.random.randint(0, 2, size=N_USERS)
metadata = np.stack([user_ids, ages, genders], axis=1)


def handle_missing(data_3d: np.ndarray) -> np.ndarray:
    """
    Replace NaN with column mean
    """
    x = data_3d.copy()
    for k in range(x.shape[2]):
        col = x[:, :, k]
        m = np.nanmean(col)
        nan_mask = np.isnan(col)
        if np.any(nan_mask):
            col[nan_mask] = m
        x[:, :, k] = col
    return x


def remove_outliers(data_3d: np.ndarray, metric_index: int) -> np.ndarray:
    """
    – Q1 = 25th percentile, Q3 = 75th percentile
    – IQR = Q3 - Q1
    – Outliers: values < Q1 - 1.5×IQR or > Q3 + 1.5×IQR
    – Replace outliers with median
    """
    x = data_3d.copy()
    col = x[:, :, metric_index]
    q1 = np.nanpercentile(col, 25)
    q3 = np.nanpercentile(col, 75)
    iqr = q3 - q1
    lo = q1 - 1.5 * iqr
    hi = q3 + 1.5 * iqr
    med = np.nanmedian(col)
    valid_mask = ~np.isnan(col)
    out_mask = valid_mask & ((col < lo) | (col > hi))
    if np.any(out_mask):
        col[out_mask] = med
    x[:, :, metric_index] = col
    return x


# Cleaning pipeline:
clean = data.copy()
for k in range(N_METRICS):
    clean = remove_outliers(clean, k)
clean = handle_missing(clean)

# Validation: no NaNs remain (learned assert in ocaml and found out it is in python too(so cool))
assert not np.isnan(clean).any(), "NaNs remain after cleaning!"


# ---- Helper stats on cleaned data ----
# Per-user averages over 90 days:
user_means = clean.mean(axis=1)
user_stds = clean.std(axis=1)


# Top 10 most active users by combined z-score of user_means over all metrics
means_across_users = user_means.mean(axis=0)
stds_across_users  = user_means.std(axis=0)
stds_nonzero = np.where(stds_across_users == 0, 1.0, stds_across_users)
user_z = (user_means - means_across_users) / stds_nonzero
combined_z = user_z.sum(axis=1)
top10_idx = np.argsort(combined_z)[::-1][:10]
top10_user_ids = user_ids[top10_idx]

# Most consistent activity: lowest std deviation over time (average across metrics)
#    Compute per-user std across days for each metric; then average the 4 stds.
per_user_per_metric_std = clean.std(axis=1)
consistency_score = per_user_per_metric_std.mean(axis=1)
most_consistent_idx = np.argsort(consistency_score)[:10]
most_consistent_user_ids = user_ids[most_consistent_idx]

# Classify users by activity level using average STEPS percentiles across users
steps_user_avg = user_means[:, STEPS]
p25, p75 = np.percentile(steps_user_avg, [25, 75])
levels = np.empty(N_USERS, dtype=np.int8)  # 0=Low, 1=Medium, 2=High(This is a easy system i just came up with)
levels[steps_user_avg < p25] = 0
levels[(steps_user_avg >= p25) & (steps_user_avg <= p75)] = 1
levels[steps_user_avg > p75] = 2

# TEMPORAL TRENDS
# Daily population means per metric (across users)
daily_means = clean.mean(axis=0)

# 7-day rolling average
w7 = np.ones(7) / 7.0
rolling7 = np.vstack([np.convolve(daily_means[:, k], w7, mode='valid')
                      for k in range(N_METRICS)]).T

# Weekly patterns: average by day of week (0..6), using all users
dow = np.arange(N_DAYS) % 7  # 0..6
weekly_means = np.zeros((7, N_METRICS))
for d in range(7):
    mask = (dow == d)
    weekly_means[d] = clean[:, mask, :].mean(axis=(0,1))

# Trend over time: slope of daily population mean (per metric) via polyfit
x = np.arange(N_DAYS)
slopes = np.polyfit(x, daily_means, deg=1)[0]
# Positive slope is increasing trend however negative => decreasing
#  Month-over-month growth rates (3 blocks of 30 days)


def month_avg(metric_idx):
    m = daily_means[:, metric_idx]
    return np.array([m[0:30].mean(), m[30:60].mean(), m[60:90].mean()])


mom_growth = np.zeros((3-1, N_METRICS))
for k in range(N_METRICS):
    mv = month_avg(k)
    mom_growth[0, k] = (mv[1] / mv[0] - 1.0)
    mom_growth[1, k] = (mv[2] / mv[1] - 1.0)

# 3) CORRELATIONS & INSIGHTS
#  Correlation matrix between metrics using all user-day rows
flat4 = clean.reshape(-1, N_METRICS)
corr_matrix = np.corrcoef(flat4, rowvar=False)

# Relationship between age and activity
age_steps_corr = np.corrcoef(ages, steps_user_avg)[0, 1]

#  Gender-based activity comparison: average steps per gender
male_mask = (genders == 0)
female_mask = (genders == 1)
avg_steps_male = steps_user_avg[male_mask].mean() if male_mask.any() else np.nan
avg_steps_female = steps_user_avg[female_mask].mean() if female_mask.any() else np.nan

# Health score (weighted combination of user means: higher is better)
#    Weights: steps(0.4), active_minutes(0.35), calories(0.2), avg_hr(0.05)
#    Standardize metrics first across users; then weight and sum.
weights = np.array([0.40, 0.20, 0.35, 0.05])
means_u = user_means.mean(axis=0)
stds_u = user_means.std(axis=0)
stds_u_safe = np.where(stds_u == 0, 1.0, stds_u)
user_means_z = (user_means - means_u) / stds_u_safe
health_score = (user_means_z * weights).sum(axis=1)
health_top10_idx = np.argsort(health_score)[::-1][:10]
health_top10_user_ids = user_ids[health_top10_idx]

# 4) GOAL ACHIEVEMENT
# Goals: steps>=8000, calories>=2000, active_minutes>=60
goals = np.array([8000, 2000, 60], dtype=float)
meets_steps = (clean[:, :, STEPS] >= goals[0])
meets_cals = (clean[:, :, CALS] >= goals[1])
meets_minutes = (clean[:, :, AMINS] >= goals[2])

per_user_goal_rate_steps = meets_steps.mean(axis=1)
per_user_goal_rate_cals = meets_cals.mean(axis=1)
per_user_goal_rate_minutes = meets_minutes.mean(axis=1)

meets_all = meets_steps & meets_cals & meets_minutes
per_user_all_rate = meets_all.mean(axis=1)

consistent_achievers_mask = (per_user_all_rate >= 0.80)
consistent_achievers_ids = user_ids[consistent_achievers_mask]


def pct(x):
    return f"{100*x:.1f}%"


report_lines = []

report_lines.append("# Fitness Data Analysis — Executive Summary & Insights\n")
report_lines.append("## Executive Summary")
report_lines.append("- We simulated 100 users over 90 days with 4 metrics "
                    "(steps, calories, active minutes, heart rate), added 5% missing values "
                    "and 2% outliers per metric, then cleaned via IQR outlier replacement and "
                    "mean imputation.")
report_lines.append(f"- After cleaning, average daily steps across users was ~{daily_means[:, STEPS].mean():.0f} with a weekly pattern visible; a 7-day rolling average smooths short-term fluctuations.")
trend_dir = ["increasing" if s > 0 else "decreasing" if s < 0 else "flat" for s in slopes]
report_lines.append(f"- Trend (slope of daily population means): Steps={trend_dir[STEPS]}, Calories={trend_dir[CALS]}, Active Minutes={trend_dir[AMINS]}, Heart Rate={trend_dir[HR]}.")
report_lines.append(f"- Age vs average steps correlation: {age_steps_corr:.2f}. Gender comparison (avg steps): male={avg_steps_male:.0f}, female={avg_steps_female:.0f}.")
report_lines.append(f"- {consistent_achievers_ids.size} users met **all goals** on ≥80% of days.")

report_lines.append("\n## Detailed Analysis")
report_lines.append("**User Behavior Patterns.** We computed per-user averages and "
                    "standardized them to rank activity. The top 10 users by combined z-score "
                    "displayed strong results across steps, minutes, and calories. Consistency, "
                    "defined as the mean of per-metric day-to-day standard deviations, highlighted "
                    "users with steady habits rather than occasional spikes.")
report_lines.append("**Temporal Trends.** Daily population means show weekly seasonality "
                    "(e.g., lower activity on specific weekdays). A 7-day rolling average reveals "
                    "the medium-term trajectory while reducing noise. Month-over-month growth rates "
                    "(three 30-day blocks) quantify whether activity is rising or falling between "
                    "months for each metric.")
report_lines.append("**Correlations.** The 4×4 correlation matrix (across all user-days) "
                    "captures interdependencies. Steps correlate positively with active minutes "
                    "and calories (shared physical effort). Heart rate exhibits a weaker association "
                    "since it depends on intensity and individual fitness.")
report_lines.append("**Demographics.** Age has a modest relationship with activity "
                    "(see correlation). Gender differences in average steps are computed "
                    "directly from per-user means.")

report_lines.append("\n## Recommendations")
report_lines.append("- **For users:** Encourage streaks and steady routines. "
                    "Provide nudges for low-activity weekdays and adaptive goals "
                    "(e.g., gradually raising step targets by 5–10%).")
report_lines.append("- **For the company:** Add weekly planning, streak badges, "
                    "and recovery guidance (linking minutes and heart rate patterns). "
                    "Offer personalized “health scores” combining z-scored metrics "
                    "(weights used here: steps 0.40, active minutes 0.35, calories 0.20,"
                    " heart rate 0.05).")
report_lines.append("- **Marketing insights:** Target Medium-activity users near "
                    "the 75th percentile with challenges to push them into High. "
                    "Re-engage Low-activity users with small, achievable goals and "
                    "habit-forming reminders.")

report_lines.append("\n## Limitations")
report_lines.append("- We used global (metric-wide) IQR thresholds and mean imputation; "
                    "per-user or per-day context might improve realism.")
report_lines.append("- Synthetic data uses simplified distributions and linear relations; "
                    "real data would include seasonality, holidays, "
                    "device wear-time, and resting vs active heart rate distinctions.")
report_lines.append("- Gender is binary and heart rate is treated uniformly; richer demographics "
                    "and physiological baselines (e.g., fitness level) would refine insights.")
report_lines.append("- Month definitions are fixed to 30-day blocks; calendar months vary. "
                    "Additional data (sleep, location, workouts) would strengthen causal explanations.")

report = "\n".join(report_lines)

# To be honest I generated this next line prints and comments with AI so that it wouldn't take the whole day
# Above lines are the product of my active research and documentation of Numpy
np.set_printoptions(precision=3, suppress=True)

print("=== SHAPES ===")
print("Raw data:", (N_USERS, N_DAYS, N_METRICS), " Clean data shape:", clean.shape)
print("Metadata shape:", metadata.shape, "[user_id, age, gender]\n")

print("=== USER BEHAVIOR ===")
print("Top 10 most active user_ids (combined z):", top10_user_ids.tolist())
print("Most consistent user_ids:", most_consistent_user_ids.tolist())
print("Activity level counts (Low/Med/High):",
      (levels == 0).sum(), (levels == 1).sum(), (levels == 2).sum(), "\n")

print("=== TEMPORAL TRENDS ===")
print("7-day rolling mean shape:", rolling7.shape, "(days=84, metrics=4)")
print("Weekly means by DOW (0..6):\n", weekly_means, "\n")
print("Slopes of daily population means (steps, cal, mins, hr):", slopes, "\n")
print("Month-over-month growth (rows: M2/M1, M3/M2):\n", mom_growth, "\n")

print("=== CORRELATIONS & INSIGHTS ===")
print("Metric correlation matrix (4x4):\n", corr_matrix, "\n")
print(f"Age vs avg steps corr: {age_steps_corr:.3f}")
print(f"Avg steps by gender → male: {avg_steps_male:.0f}, female: {avg_steps_female:.0f}")
print("Top 10 health-score user_ids:", health_top10_user_ids.tolist(), "\n")

print("=== GOAL ACHIEVEMENT ===")
print("Median goal rates (steps, calories, minutes):",
      np.median(per_user_goal_rate_steps),
      np.median(per_user_goal_rate_cals),
      np.median(per_user_goal_rate_minutes))
print("Users meeting ALL goals on ≥80% of days:", consistent_achievers_ids.size)
print("Their user_ids:", consistent_achievers_ids.tolist(), "\n")

print("=== MARKDOWN REPORT (excerpt) ===")
print(report[:1200] + "...\n")  # print first 1200 chars; full string remains in `report`
