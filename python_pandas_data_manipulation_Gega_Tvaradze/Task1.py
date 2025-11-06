# ======================================================
# Project 2 - Task 1: Pandas Fundamentals & Exploration
# Name: Gega Tvaradze
# Honor Code: I certify this work is my own
# ======================================================

import pandas as pd

# -----------------------------
# Part A: Data Loading
# -----------------------------

customers = pd.read_csv("customers.csv")
products = pd.read_csv("products.csv")
transactions = pd.read_csv("transactions.csv")

print("\n--- Customers ---")
print(customers.head(), "\n")
print(customers.info(), "\n")

print("\n--- Products ---")
print(products.head(), "\n")
print(products.info(), "\n")

print("\n--- Transactions ---")
print(transactions.head(), "\n")
print(transactions.info(), "\n")

# I added this so the types for datetimes doesn't create errors(couldn't coerce)
customers["registration_date"] = pd.to_datetime(
    customers["registration_date"], errors="coerce"
)

transactions["transaction_date"] = pd.to_datetime(
    transactions["transaction_date"], errors="coerce"
)


# ======================================================
# Part B: Data Exploration
# ======================================================


def explore_dataframe(df: pd.DataFrame, name: str):
    print(f"\n{'='*30}")
    print(f"Exploring {name} DataFrame")
    print(f"{'='*30}\n")

    # Basic Information
    print("Basic Information:")
    print("First 5 rows:\n", df.head(), "\n")
    print("Last 5 rows:\n", df.tail(), "\n")
    print(f"Shape: {df.shape}")
    print("Column Names:", list(df.columns))
    print("Data Types:\n", df.dtypes, "\n")
    print("Memory Usage:")
    print(df.info(memory_usage='deep'))
    print("\n" + "-"*50 + "\n")

    # Statistical Summary
    print("Statistical Summary:")
    print("Numerical Columns Summary:\n", df.describe(), "\n")
    print("Categorical Columns Summary:\n", df.describe(include='object'), "\n")
    print("Unique Value Counts per Column:\n", df.nunique(), "\n")
    print("\n" + "-"*50 + "\n")

    # Data Quality Check
    print("Data Quality Check:")
    print("Missing Values per Column:\n", df.isnull().sum(), "\n")
    print(f"Duplicate Rows: {df.duplicated().sum()}\n")

    # here I am trying to find some anomalies(basic anomaly detection for numeric columns)
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    print("Potential Outlier Overview:")
    for col in numeric_cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        print(f"{col}: {outliers} potential outliers")
    print("\n" + "=" * 50 + "\n")


# running the function for all csv files
explore_dataframe(customers, "Customers")
explore_dataframe(products, "Products")
explore_dataframe(transactions, "Transactions")

# --- Quick fixes for analysis ---

# 1) Clean 'age' -> extract the numeric part and coerce to float ( age was messed up in types)


def clean_age(s):
    s = s.astype(str).str.lower().str.strip()
    # grab the first number (handles "66", "66 years", "66yrs", etc.)
    num = s.str.extract(r'(\d+(?:\.\d+)?)', expand=False)
    return pd.to_numeric(num, errors="coerce")


customers["age_clean"] = clean_age(customers["age"])

# Optional sanity bounds (tweak if needed)
customers.loc[(customers["age_clean"] < 13) | (customers["age_clean"] > 110), "age_clean"] = pd.NA

# 2) Normalize country names (US/USA → United States)
country_map = {
    "US": "United States",
    "USA": "United States",
    "U.S.": "United States",
}
customers["country_norm"] = customers["country"].replace(country_map).str.strip()


# ======================================================
# Part C: Basic Analysis (40%)
# ======================================================


print("\n================ CUSTOMER ANALYSIS ================\n")

# Use normalized country
cust_by_country = customers["country_norm"].value_counts().sort_values(ascending=False)
print("Customers by country (normalized):\n", cust_by_country, "\n")

# Use cleaned age
age_stats = customers["age_clean"].agg(min="min", max="max", mean="mean", median="median").round(2)
print("Age distribution (min/max/mean/median):\n", age_stats, "\n")

# Registrations per month
regs_by_month = (
    customers.assign(reg_month=customers["registration_date"].dt.to_period("M"))
             .groupby("reg_month", dropna=True)["customer_id"].count()
             .sort_index()
)
top_reg_month = regs_by_month.idxmax() if not regs_by_month.empty else None
print("Registrations per month:\n", regs_by_month, "\n")
print("Month with most new registrations:", top_reg_month, "\n")


print("\n================ PRODUCT ANALYSIS ================\n")

# 1) How many products in each category?
prod_by_cat = products["category"].value_counts().sort_values(ascending=False)
print("Products by category:\n", prod_by_cat, "\n")

# 2) Average price per category
avg_price_per_cat = products.groupby("category", dropna=False)["price"].mean().round(2).sort_values(ascending=False)
print("Average price per category:\n", avg_price_per_cat, "\n")

# 3) Which products are out of stock (stock == 0)?
out_of_stock = products[products["stock"].fillna(0) == 0][["product_id", "product_name", "category", "stock"]]
print("Out-of-stock products (stock == 0):\n", out_of_stock, "\n")

print("\n================ TRANSACTION ANALYSIS ================\n")

# 1) How many transactions per payment method?
tx_by_pay = transactions["payment_method"].value_counts().sort_values(ascending=False)
print("Transactions by payment method:\n", tx_by_pay, "\n")

# 2) Most popular product:
#    (a) by number of transactions; (b) by total quantity sold — show both for clarity.
tx_per_product = transactions.groupby("product_id")["transaction_id"].count().sort_values(ascending=False)
qty_per_product = transactions.groupby("product_id")["quantity"].sum().sort_values(ascending=False)

# Map to product names
prod_lookup = products.set_index("product_id")["product_name"]
most_tx_prod_id = tx_per_product.index[0]
most_qty_prod_id = qty_per_product.index[0]
print("Most popular product by #transactions:",
      f"{prod_lookup.get(most_tx_prod_id, most_tx_prod_id)}  (product_id={most_tx_prod_id}, "
      f"tx_count={tx_per_product.iloc[0]})")
print("Most popular product by quantity sold:",
      f"{prod_lookup.get(most_qty_prod_id, most_qty_prod_id)}  (product_id={most_qty_prod_id}, "
      f"total_qty={qty_per_product.iloc[0]})\n")

# 3) Which customer made the most purchases? (by number of transactions)
tx_per_customer = transactions.groupby("customer_id")["transaction_id"].count().sort_values(ascending=False)
top_cust_id = tx_per_customer.index[0]
cust_lookup = customers.set_index("customer_id")[["name", "email"]]
top_cust_row = cust_lookup.loc[top_cust_id] if top_cust_id in cust_lookup.index else None
print("Top customer by #purchases:",
      f"{top_cust_row['name']} ({top_cust_row['email']})" if top_cust_row is not None else top_cust_id,
      f"with {tx_per_customer.iloc[0]} transactions\n")


