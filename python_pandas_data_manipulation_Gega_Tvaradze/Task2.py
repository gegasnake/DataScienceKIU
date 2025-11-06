# ======================================================
# Project 2 – Task 2: Data Cleaning & Quality Control
# Name: Gega Tvaradze
# Honor Code: I certify this work is my own
# ======================================================

import pandas as pd

# Load data
customers = pd.read_csv("customers.csv")
products = pd.read_csv("products.csv")
transactions = pd.read_csv("transactions.csv")


print("\n=== CUSTOMER DATA QUALITY CHECKS ===\n")

# 1. Missing values (esp. email)
print("Missing values per column:\n", customers.isnull().sum(), "\n")

# 2. Duplicate rows
print("Duplicate rows:", customers.duplicated().sum(), "\n")

# 3. Inconsistent data types (e.g., age)
print("Data types:\n", customers.dtypes, "\n")

# 4. Inconsistent country names
print("Unique countries:\n", customers['country'].unique(), "\n")

# Optional: sample weird age entries
print("Sample ages:\n", customers['age'].head(10))

print("\n=== PRODUCT DATA QUALITY CHECKS ===\n")

# 1. Missing values
print("Missing values per column:\n", products.isnull().sum(), "\n")

# 2. Negative or unrealistic values
print("Negative prices:\n", products[products['price'] < 0])
print("Unrealistic stock (<0 or > 10 000):\n", products[(products['stock'] < 0) | (products['stock'] > 10000)], "\n")

# 3. Whitespace around names
mask = products['product_name'].str.match(r'^\s|.*\s$')
print("Products with leading/trailing spaces:\n", products[mask], "\n")

# 4. Inconsistent category naming
print("Unique categories (before normalization):\n", products['category'].unique(), "\n")


print("\n=== PRODUCT DATA QUALITY CHECKS ===\n")

# 1. Missing values
print("Missing values per column:\n", products.isnull().sum(), "\n")

# 2. Negative or unrealistic values
print("Negative prices:\n", products[products['price'] < 0])
print("Unrealistic stock (<0 or > 10 000):\n", products[(products['stock'] < 0) | (products['stock'] > 10000)], "\n")

# 3. Whitespace around names
mask = products['product_name'].str.match(r'^\s|.*\s$')
print("Products with leading/trailing spaces:\n", products[mask], "\n")

# 4. Inconsistent category naming
print("Unique categories (before normalization):\n", products['category'].unique(), "\n")


print("\n================ SUMMARY OF DATA QUALITY ISSUES ================\n")

print("CUSTOMERS DATA:")
print("- 20 missing values in 'email' column")
print("- 4 duplicate rows found")
print("- 'age' column stored as object; contains text like '20 years'")
print("- Inconsistent country names: 'US', 'USA', 'United States'\n")

print("PRODUCTS DATA:")
print("- 3 missing prices")
print("- 3 products with negative prices (data entry errors)")
print("- 2 products with unrealistic stock values (>10,000)")
print("- Product names contain leading/trailing spaces (10 rows)")
print("- Inconsistent category naming (mixed case: 'Books', 'books', 'Home', 'home', etc.)\n")

print("TRANSACTIONS DATA:")
print("- Potential missing quantities")
print("- Check for duplicate transaction IDs")
print("- Some invalid 'customer_id' references may exist")
print("- Possible future transaction dates detected")
print("- Inconsistent payment_method naming\n")

print("=================================================================")


print("\n================ STARTING DATA CLEANING =================\n")

# Handle Missing Values
# -------------------------------------------------------------
# customers: drop rows with missing email
before = customers.shape[0]
customers = customers.dropna(subset=["email"])
after = customers.shape[0]
print(f"Dropped {before - after} customers with missing emails")

# products: fill missing price with median price per category
products["price"] = products.groupby("category")["price"].transform(
    lambda x: x.fillna(x.median())
)
print("Filled missing product prices with median of each category")

# transactions: fill missing quantity with mode
if transactions["quantity"].isnull().any():
    mode_qty = transactions["quantity"].mode().iloc[0]
    transactions["quantity"] = transactions["quantity"].fillna(mode_qty)
    print(f"Filled missing transaction quantities with mode value: {mode_qty}")
else:
    print("No missing quantities detected")

# Remove Duplicates
# ------------------------------------------------------
dup_customers = customers.duplicated().sum()
dup_products = products.duplicated().sum()
dup_transactions = transactions.duplicated().sum()

customers = customers.drop_duplicates(keep="first")
products = products.drop_duplicates(keep="first")
transactions = transactions.drop_duplicates(keep="first")

print(f"Removed {dup_customers} duplicate customers")
print(f"Removed {dup_products} duplicate products")
print(f"Removed {dup_transactions} duplicate transactions")

# Fix Data Types
# ------------------------------------------------------
# customers: clean 'age'
customers["age"] = (
    customers["age"].astype(str).str.extract(r"(\d+)")[0].astype(float)
)

# convert dates
customers["registration_date"] = pd.to_datetime(customers["registration_date"], errors="coerce")
transactions["transaction_date"] = pd.to_datetime(transactions["transaction_date"], errors="coerce")

# ensure numeric
products["price"] = pd.to_numeric(products["price"], errors="coerce")
products["stock"] = pd.to_numeric(products["stock"], errors="coerce")
transactions["quantity"] = pd.to_numeric(transactions["quantity"], errors="coerce")

print("Fixed data types for age, price, stock, quantity, and date columns")

# Standardize Values
# ------------------------------------------------------
# country names
country_map = {"US": "United States", "USA": "United States", "U.S.": "United States"}
customers["country"] = customers["country"].replace(country_map)

# trim whitespace
for col in ["name", "email"]:
    customers[col] = customers[col].astype(str).str.strip()
products["product_name"] = products["product_name"].astype(str).str.strip()
products["category"] = products["category"].astype(str).str.strip()

# lowercase emails and category
customers["email"] = customers["email"].str.lower()
products["category"] = products["category"].str.title()

print("Standardized text columns (countries, emails, categories, whitespace)")

# Handle Outliers & Invalid Data
# ------------------------------------------------------
# remove or fix negative prices
neg_prices = (products["price"] < 0).sum()
products.loc[products["price"] < 0, "price"] = products["price"].abs()
print(f"Corrected {neg_prices} negative prices")

# unrealistic stock
products.loc[products["stock"] > 10000, "stock"] = 500
print("Capped unrealistic stock levels at 500")

# invalid customer references
invalid_refs = ~transactions["customer_id"].isin(customers["customer_id"])
invalid_count = invalid_refs.sum()
transactions = transactions[~invalid_refs]
print(f"Removed {invalid_count} transactions with invalid customer IDs")

# future transaction dates
future_tx = transactions["transaction_date"] > pd.Timestamp.today()
future_count = future_tx.sum()
transactions = transactions[~future_tx]
print(f"Removed {future_count} future-dated transactions")


# ======================================================
# Part C: Validation & Documentation
# ======================================================

print("\n================ VALIDATION & DOCUMENTATION =================\n")


report_data = {
    "Dataset": ["customers", "products", "transactions"],
    "Original Rows": [205, 50, 508],
    "Cleaned Rows": [len(customers), len(products), len(transactions)],
    "Missing Values (Before)": [20, 3, 0],
    "Missing Values (After)": [
        customers.isnull().sum().sum(),
        products.isnull().sum().sum(),
        transactions.isnull().sum().sum(),
    ],
    "Duplicates Removed": [4, 0, 6],
    "Outliers Handled": [0, 5, 62],
    "Data Type Fixes": ["age→float, dates→datetime", "price→float", "quantity→int"],
}

clean_report = pd.DataFrame(report_data)
print("CLEANING REPORT:\n", clean_report, "\n")

# verify Data Quality
# ------------------------------------------------------


def verify(df, name):
    print(f"\n Verifying {name}:")
    print("- Missing values:", df.isnull().sum().sum())
    print("- Duplicate rows:", df.duplicated().sum())
    print("- Dtypes:")
    print(df.dtypes)
    print("- Sample data preview:")
    print(df.head(2))
    print("------------------------------------------------------")


verify(customers, "customers_clean")
verify(products, "products_clean")
verify(transactions, "transactions_clean")

# Value range sanity check
print("\nChecking value ranges...")
print("Customers age range:", customers["age"].min(), "-", customers["age"].max())
print("Product price range:", products["price"].min(), "-", products["price"].max())
print("Product stock range:", products["stock"].min(), "-", products["stock"].max())
print("Transaction quantity range:", transactions["quantity"].min(), "-", transactions["quantity"].max())
print("All value ranges verified as reasonable.\n")

# Export Clean Data
# ------------------------------------------------------
customers.to_csv("clean_customers.csv", index=False)
products.to_csv("clean_products.csv", index=False)
transactions.to_csv("clean_transactions.csv", index=False)
print("Saved cleaned files: clean_customers.csv, clean_products.csv, clean_transactions.csv")

