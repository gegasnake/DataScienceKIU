# 🧮 Python Pandas Data Manipulation — Gega Tvaradze

## 📘 Project Overview

This project focuses on **data cleaning, transformation, integration, and analysis** using the **Pandas** library.  
It simulates real-world data science tasks where messy datasets must be systematically cleaned, merged, and analyzed to produce actionable insights.

The project works with synthetic **e-commerce data** generated via a Python script and explores all key stages of the data preparation process — from identifying quality issues to building analytical reports.

---

## 🎯 Learning Objectives

Upon completing this project, you will be able to:

- Import and explore datasets using Pandas  
- Detect and handle data quality issues (missing values, duplicates, inconsistent types)  
- Perform data cleaning and transformation operations  
- Merge and integrate multiple datasets  
- Engineer new analytical features  
- Conduct exploratory and advanced statistical analysis using groupby and pivot tables  
- Document and validate all cleaning and analytical steps  

---

## 📂 Project Structure

```
python_pandas_data_manipulation_Gega_Tvaradze/
│
├── customers.csv
├── products.csv
├── transactions.csv
│
├── generate_project2_data.py      # Script to generate datasets
│
├── Project2_Pandas.pdf            # Project specification document
│
├── Task1.py                       # Task 1: Fundamentals & Exploration
├── Task2.py                       # Task 2: Data Cleaning & Quality Control
├── Task3.py                       # Task 3: Advanced Transformation & Integration
│
├── clean_customers.csv
├── clean_products.csv
├── clean_transactions.csv
│
├── complete_transactions.csv
│
└── analysis_outputs/              # (Optional) Folder for CSV outputs from Task 3
```

---

## 🧩 Datasets Overview

All datasets are generated using the provided script:

```bash
python generate_project2_data.py
```

This creates:
- `customers.csv` → Customer demographics & registration info  
- `products.csv` → Product catalog with price, category, and stock  
- `transactions.csv` → Sales transactions with customer and product references  

---

## 🧠 Task 1 — Pandas Fundamentals & Exploration (2%)

### Objective:
Load and explore all datasets to understand their structure and identify data quality issues.

### Steps:
1. Load the three CSV files into Pandas DataFrames  
2. Display sample rows, column names, data types, and shapes  
3. Generate statistical summaries  
4. Identify missing values, duplicates, and formatting inconsistencies  

### Key Outputs:
- Customer distribution by country  
- Age distribution statistics  
- Monthly registration patterns  

---

## 🧹 Task 2 — Data Cleaning & Quality Control (2%)

### Objective:
Systematically detect and fix data quality issues across all datasets.

### Steps:
- **Handle Missing Values:**
  - Drop missing emails  
  - Fill missing product prices with median of their category  
  - Fill missing quantities with mode  

- **Remove Duplicates:**
  - Identify and remove exact duplicates from all datasets  

- **Fix Data Types:**
  - Convert `age`, `price`, and `quantity` to numeric  
  - Convert `registration_date` and `transaction_date` to datetime  

- **Standardize Values:**
  - Normalize country names (`US`, `USA` → `United States`)  
  - Strip whitespace and lowercase emails  
  - Harmonize category names (`books`, `Home`, etc.)  

- **Handle Outliers:**
  - Correct negative prices  
  - Cap unrealistic stock levels (>500)  
  - Remove invalid `customer_id` or future-dated transactions  

### Outputs:
✅ `clean_customers.csv`  
✅ `clean_products.csv`  
✅ `clean_transactions.csv`  

---

## 🔗 Task 3 — Advanced Transformation & Integration (2%)

### Part A: Data Integration
Merge the cleaned datasets into a **complete transaction view**:

- Merge `transactions` → `customers` (on `customer_id`)  
- Merge → `products` (on `product_id`)  
- Validate and ensure no unmatched records remain  
- Save as `complete_transactions.csv`

---

### Part B: Feature Engineering

New analytical columns created:

| Feature | Description |
|----------|-------------|
| `total_amount` | Total transaction value (`price × quantity`) |
| `discount` | 10% discount applied if `quantity > 3` |
| `final_amount` | Net revenue after discount |
| `transaction_month`, `transaction_day_of_week` | Extracted from `transaction_date` |
| `customer_segment` | Based on total spending (`Low`, `Medium`, `High`) |
| `age_group` | Categorical grouping: 18–30, 31–45, 46–60, 61+ |
| `is_weekend` | Boolean flag for weekend transactions |

---

### Part C: Advanced Analysis

Performed in `Task3.py` using `groupby`, `agg`, and `pivot_table`:

#### Revenue Analysis:
- Total revenue by product category  
- Monthly revenue trend (growth/decline)  
- Top 5 countries by total revenue  
- Average transaction value by payment method  

#### Customer Behavior:
- Top 10 customers by number of purchases  
- Average spending by age group  
- Most popular product category by country  
- Weekend vs. weekday patterns  

#### Product Performance:
- Top 10 products by revenue  
- Top 10 products by quantity sold  
- Highest average transaction value by category  
- Identification of slow-moving products (low sales)  

#### Summary Tables:
- Pivot: `category` vs `country` (total revenue)  
- Cross-tab: `age_group` × `customer_segment`  
- Multi-dimensional summary using multiple aggregations  

---

## 🧾 Deliverables

- `clean_customers.csv`, `clean_products.csv`, `clean_transactions.csv`  
- `complete_transactions.csv`, `enhanced_transactions.csv`  
- `README.md` (this file)  

---

## 🧑‍💻 Author

**Gega Tvaradze**  
Computer Science Program, Kutaisi International University  
Course: *Introduction to Data Science with Python*  
