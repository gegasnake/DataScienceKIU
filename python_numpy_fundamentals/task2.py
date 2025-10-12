import numpy as np
np.random.seed(42)

# Temperature Data
temperatures = np.random.uniform(low=-10.0, high=40.0, size=(365, 5))

print("Temperature Data (first 5 rows):")
print(temperatures[:5])

print("\n--- Array Info ---")
print("Shape:", temperatures.shape)
print("Dimensions:", temperatures.ndim)
print("Data type:", temperatures.dtype)
print("Size (number of elements):", temperatures.size)

# Sales Matrix
sales = np.random.randint(low=1000, high=5001, size=(12, 4))

# Display results
print("Sales Matrix (12 months × 4 categories):")
print(sales)

print("\n--- Array Info ---")
print("Shape:", sales.shape)
print("Dimensions:", sales.ndim)
print("Data type:", sales.dtype)
print("Size (number of elements):", sales.size)


# Special Arrays
identity_matrix = np.eye(5)
print("Identity Matrix (5x5):")
print(identity_matrix)

# --- Array of 50 evenly spaced values from 0 to 100 ---
evenly_spaced = np.linspace(start=0, stop=100, num=50)
print("\nArray of 50 evenly spaced values from 0 to 100:")
print(evenly_spaced)

print("\n--- Array Info ---")
print("Identity matrix shape:", identity_matrix.shape)
print("Evenly spaced array shape:", evenly_spaced.shape)


# Basic Slicing
# extracting January data (first 31 days, all 5 cities)
january_data = temperatures[:31, :]
print("\nJanuary Data Shape:", january_data.shape)
print(january_data)

# extracting Summer months (June–August: days 152–243 inclusive)
# Remember: Python slicing is exclusive of the end index, so we use 244
summer_data = temperatures[152:244, :]
print("\nSummer Data Shape:", summer_data.shape)
print(summer_data[:10])

# getting weekend data (every 7th day starting from day 5 → index 4)
weekend_data = temperatures[4::7, :]
print("\nWeekend Data Shape:", weekend_data.shape)
print(weekend_data[:3])


# Boolean Indexing
hot_mask = (temperatures > 35).any(axis=1)
hot_days_idx = np.where(hot_mask)[0]
hot_days = temperatures[hot_mask]
print("\nHot days count:", hot_mask.sum())
print("First 5 hot day indices:", hot_days_idx[:5])

# Count freezing days (< 0°C) for each city
freezing_counts_per_city = (temperatures < 0).sum(axis=0)
print("Freezing day counts per city:", freezing_counts_per_city)

# Mask for comfortable days
comfortable_mask = (temperatures >= 15) & (temperatures <= 25)
print("Comfortable readings count:", comfortable_mask.sum())

np.maximum(temperatures, -5, out=temperatures)
print("Min temperature after cleaning:", temperatures.min())

specific_days = temperatures[[0, 100, 200, 300, 364], :]
print("Specific days shape:", specific_days.shape)
print(specific_days)


quarters = np.array_split(temperatures, 4)
quarterly_avg = np.array([q.mean(axis=0) for q in quarters])

print("\nQuarterly averages shape:", quarterly_avg.shape)
print(quarterly_avg)


# Compute each city’s annual mean temperature
annual_avg_per_city = temperatures.mean(axis=0)

# Get indices that would sort in descending order
sorted_indices = np.argsort(annual_avg_per_city)[::-1]

# Rearrange cities
sorted_temperatures = temperatures[:, sorted_indices]

print("\nAnnual average per city:", annual_avg_per_city)
print("City order (descending):", sorted_indices)
print("Rearranged array shape:", sorted_temperatures.shape)


# --- Mean, Median, Std Deviation for each city ---
mean_per_city = np.mean(temperatures, axis=0)
median_per_city = np.median(temperatures, axis=0)
std_per_city = np.std(temperatures, axis=0)

print("=== Statistics per City ===")
for i in range(5):
    print(f"City {i+1}: mean={mean_per_city[i]:.2f}, median={median_per_city[i]:.2f}, std={std_per_city[i]:.2f}")


# --- Hottest and Coldest Day of the Year ---
# Compute daily mean across all cities
daily_avg = np.mean(temperatures, axis=1)

hottest_day_index = np.argmax(daily_avg)
coldest_day_index = np.argmin(daily_avg)

print("\n=== Hottest and Coldest Day (Average Across Cities) ===")
print(f"Hottest Day: Day {hottest_day_index+1}, Avg Temp = {daily_avg[hottest_day_index]:.2f}°C")
print(f"Coldest Day: Day {coldest_day_index+1}, Avg Temp = {daily_avg[coldest_day_index]:.2f}°C")

# ---Temperature Range per City ---
temp_range_per_city = np.max(temperatures, axis=0) - np.min(temperatures, axis=0)
print("\n=== Temperature Range per City ===")
for i, r in enumerate(temp_range_per_city):
    print(f"City {i+1}: range = {r:.2f}°C")


# --- Correlation Between Cities ---
correlation_matrix = np.corrcoef(temperatures, rowvar=False)

print("\n=== Correlation Between Cities ===")
print(correlation_matrix)

# Total sales per product category
total_sales_per_category = np.sum(sales, axis=0)
print("\nTotal sales per category:", total_sales_per_category)

# Average monthly sales per category
avg_sales_per_category = np.mean(sales, axis=0)
print("Average monthly sales per category:", np.round(avg_sales_per_category, 2))

# Identify best performing month overall
monthly_totals = np.sum(sales, axis=1)
best_month_index = np.argmax(monthly_totals)
print("\nBest performing month overall:")
print(f"Month {best_month_index+1} with total sales = {monthly_totals[best_month_index]}")

# Identify best performing category overall
best_category_index = np.argmax(total_sales_per_category)
print("\nBest performing category overall:")
print(f"Category {best_category_index+1} with total sales = {total_sales_per_category[best_category_index]}")


# --- 7-day moving average for each city ---
window_size = 7
weights = np.ones(window_size) / window_size
moving_avg = np.apply_along_axis(lambda m: np.convolve(m, weights, mode='valid'), axis=0, arr=temperatures)

print("=== 7-Day Moving Average ===")
print("Shape:", moving_avg.shape)
print(moving_avg)

# --- Compute z-scores for each city’s temperatures ---
means = np.mean(temperatures, axis=0)
stds = np.std(temperatures, axis=0)
z_scores = (temperatures - means) / stds

print("\n=== Z-Scores per City ===")
print("Shape:", z_scores.shape)  # (365, 5)
print(z_scores)

# --- Find percentiles (25th, 50th, 75th) for each city ---
percentiles = np.percentile(temperatures, [25, 50, 75], axis=0)

print("\n=== Percentiles per City ===")
for i in range(5):
    print(f"City {i+1}: 25th={percentiles[0, i]:.2f}, 50th={percentiles[1, i]:.2f}, 75th={percentiles[2, i]:.2f}")

