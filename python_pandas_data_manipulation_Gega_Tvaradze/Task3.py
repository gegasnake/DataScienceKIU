# ======================================================
# Task 3: Advanced Transformation & Integration (2%)
# Part A: Data Integration
# Name: Gega Tvaradze
# Honor Code: I certify this work is my own
# ======================================================

import pandas as pd
import numpy as np

print("\n================ DATA INTEGRATION START =================\n")

customers = pd.read_csv("clean_customers.csv")
products = pd.read_csv("clean_products.csv")
transactions = pd.read_csv("clean_transactions.csv")

print("Loaded cleaned datasets successfully.")
print("Customers:", customers.shape)
print("Products:", products.shape)
print("Transactions:", transactions.shape, "\n")

# Merge transactions → customers → products
# ----------------------------------------------------------
# Inner joins are safest here since invalid customers/products were already removed.
# we don't want additional Nan values

# --- Ensure merge keys are unique on the right tables ---
# without making sure that the keys are unique the error will arise because there may duplicates
# and inner join will have problems(like it would have problems in real SQL

# Show any duplicate keys (for your log)
dup_cust_keys = customers[customers["customer_id"].duplicated(keep=False)].sort_values("customer_id")
dup_prod_keys = products[products["product_id"].duplicated(keep=False)].sort_values("product_id")

print(f"Duplicate customer_id rows: {dup_cust_keys.shape[0]}")
if not dup_cust_keys.empty:
    print(dup_cust_keys.head(10), "\n")

print(f"Duplicate product_id rows: {dup_prod_keys.shape[0]}")
if not dup_prod_keys.empty:
    print(dup_prod_keys.head(10), "\n")

# Keep the first occurrence of each key (business rule: first wins)
customers = customers.drop_duplicates(subset="customer_id", keep="first")
products = products.drop_duplicates(subset="product_id", keep="first")

# (Optional) assert uniqueness now
assert not customers["customer_id"].duplicated().any(), "customer_id still not unique"
assert not products["product_id"].duplicated().any(), "product_id still not unique"


merged_df = (
    transactions
    .merge(customers, on="customer_id", how="inner", validate="many_to_one")
    .merge(products, on="product_id", how="inner", validate="many_to_one")
)

print("Merged dataset shape:", merged_df.shape)
print("Expected rows (≈ transactions):", len(transactions))
print("\nSample merged view:\n", merged_df.head(5), "\n")

# Handle merge issues
# ----------------------------------------------------------
unmatched_customers = ~transactions["customer_id"].isin(customers["customer_id"])
unmatched_products = ~transactions["product_id"].isin(products["product_id"])

print(f"Unmatched customer references during merge: {unmatched_customers.sum()}")
print(f"Unmatched product references during merge: {unmatched_products.sum()}")

if len(merged_df) < len(transactions):
    loss = len(transactions) - len(merged_df)
    print(f" {loss} transaction rows dropped due to missing customer/product references.")
else:
    print(" No data loss from merging — all references matched correctly.")

print("\n================ DATA INTEGRATION COMPLETE =================\n")

# Save integrated dataset
merged_df.to_csv("complete_transactions.csv", index=False)
print("Saved merged dataset as complete_transactions.csv")


print("\n================ FEATURE ENGINEERING =================\n")

# FINANCIAL FEATURES
# ------------------------------------------------------
merged_df["total_amount"] = merged_df["price"] * merged_df["quantity"]

# 10% discount for quantity > 3
merged_df["discount"] = np.where(merged_df["quantity"] > 3,
                                 merged_df["total_amount"] * 0.10, 0)

merged_df["final_amount"] = merged_df["total_amount"] - merged_df["discount"]

print(" Financial features created: total_amount, discount, final_amount")

# TEMPORAL FEATURES
# ------------------------------------------------------
merged_df["transaction_date"] = pd.to_datetime(merged_df["transaction_date"], errors="coerce")

merged_df["transaction_month"] = merged_df["transaction_date"].dt.month_name()
merged_df["transaction_day_of_week"] = merged_df["transaction_date"].dt.day_name()

# Approximate customer age at purchase (age same year, so assume small variation)
merged_df["customer_age_at_purchase"] = merged_df["age"]

print(" Temporal features created: transaction_month, transaction_day_of_week, customer_age_at_purchase")

# CATEGORICAL FEATURES
# ------------------------------------------------------
# 3a. Customer segment based on total spending per customer
spending = merged_df.groupby("customer_id")["final_amount"].sum().reset_index()
spending["customer_segment"] = pd.cut(
    spending["final_amount"],
    bins=[-np.inf, 500, 1000, np.inf],
    labels=["Low", "Medium", "High"]
)

merged_df = merged_df.merge(spending[["customer_id", "customer_segment"]], on="customer_id", how="left")

# 3b. Age group classification
merged_df["age_group"] = pd.cut(
    merged_df["age"],
    bins=[17, 30, 45, 60, np.inf],
    labels=["18-30", "31-45", "46-60", "61+"]
)

print(" Categorical features created: customer_segment, age_group")

# 3c. Weekend flag
merged_df["is_weekend"] = merged_df["transaction_day_of_week"].isin(["Saturday", "Sunday"])


# ------------------------------------------------------
print("\n================ FEATURE ENGINEERING COMPLETE =================\n")

print("Preview of new engineered features:")
print(merged_df[[
    "customer_id", "product_id", "price", "quantity",
    "total_amount", "discount", "final_amount",
    "transaction_month", "transaction_day_of_week",
    "customer_segment", "age_group", "is_weekend"
]].head(10))

# Save the feature-enhanced dataset
merged_df.to_csv("enhanced_transactions.csv", index=False)
print("\nSaved feature-enhanced dataset as enhanced_transactions.csv")


print("\n================ ADVANCED ANALYSIS  =================\n")


# ---------- 1) REVENUE ANALYSIS ----------
rev_by_cat = merged_df.groupby("category")["final_amount"].sum().sort_values(ascending=False)
print("Total revenue by product category:\n", rev_by_cat, "\n")

monthly_rev = (merged_df
               .assign(month=merged_df["transaction_date"].dt.to_period("M"))
               .groupby("month")["final_amount"].sum()
               .sort_index()
               .to_timestamp())
print("Monthly revenue trend:\n", monthly_rev, "\n")

rev_by_country_top5 = (merged_df.groupby("country")["final_amount"]
                       .sum().sort_values(ascending=False).head(5))
print("Revenue by country (top 5):\n", rev_by_country_top5, "\n")

avg_tx_value_by_payment = merged_df.groupby("payment_method")["final_amount"].mean().round(2)
print("Average transaction value by payment method:\n", avg_tx_value_by_payment, "\n")

# Save
rev_by_cat.to_csv("aa_revenue_by_category.csv")
monthly_rev.to_csv("aa_monthly_revenue.csv")
rev_by_country_top5.to_csv("aa_revenue_by_country_top5.csv")
avg_tx_value_by_payment.to_csv("aa_avg_tx_value_by_payment.csv")

# ---------- 2) CUSTOMER BEHAVIOR ----------
# (a) Number of purchases per customer (top 10)
purchases_per_customer = (merged_df.groupby(["customer_id","name"])["transaction_id"]
                          .count().sort_values(ascending=False).head(10))
print("Top 10 customers by # purchases:\n", purchases_per_customer, "\n")
purchases_per_customer.to_csv("aa_top10_purchases_per_customer.csv")

# (b) Average spending by age group
avg_spend_by_agegroup = (
    merged_df.groupby("age_group", observed=True)["final_amount"]
    .mean()
    .round(2)
)

print("Average spending by age group:\n", avg_spend_by_agegroup, "\n")
avg_spend_by_agegroup.to_csv("aa_avg_spend_by_agegroup.csv")

# (c) Most popular product category by country (by quantity sold)
qty_by_country_cat = merged_df.groupby(["country","category"])["quantity"].sum()
most_pop_cat_by_country = qty_by_country_cat.groupby(level=0).idxmax().to_frame(name="country_category_pair")
# pretty output
most_pop_cat_pretty = most_pop_cat_by_country["country_category_pair"].apply(lambda x: pd.Series({"country": x[0], "category": x[1]}))
print("Most popular category by country (by quantity sold):\n", most_pop_cat_pretty, "\n")
most_pop_cat_pretty.to_csv("aa_most_pop_category_by_country.csv", index=False)

# (d) Weekend vs. weekday transaction patterns
weekend_summary = (merged_df.groupby("is_weekend")
                   .agg(transactions=("transaction_id","count"),
                        total_revenue=("final_amount","sum"),
                        avg_value=("final_amount","mean")).round(2))
print("Weekend vs Weekday patterns:\n", weekend_summary, "\n")
weekend_summary.to_csv("aa_weekend_vs_weekday.csv")

# ---------- 3) PRODUCT PERFORMANCE ----------
# (a) Top 10 products by revenue
top10_products_revenue = (merged_df.groupby(["product_id","product_name"])["final_amount"]
                          .sum().sort_values(ascending=False).head(10))
print("Top 10 products by revenue:\n", top10_products_revenue, "\n")
top10_products_revenue.to_csv("aa_top10_products_by_revenue.csv")