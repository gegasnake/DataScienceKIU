# 🧮 Project 1: Python & NumPy Fundamentals

**Course:** Introduction to Data Science with Python  
**Program:** Computer Science — Kutaisi International University  
**Student:** Gega Tvaradze  
**Date:** October 2025  
**Honor Code:** *I certify that this work is my own and I have not plagiarized.*

---

## 📘 Project Overview

This project demonstrates proficiency in **Python** and **NumPy** for data manipulation, computation, and analysis.  
It consists of three core tasks, each progressively building toward a real-world data analysis problem.

| Task | Title | Focus Area | Weight |
|------|--------|-------------|--------|
| 1 | Python Data Structures & Control Flow | Core Python (dicts, loops, functions) | 2% |
| 2 | NumPy Arrays & Operations | Array creation, indexing, statistics | 2% |
| 3 | Applied Data Analysis | Real-world simulation & analysis | 2% |

**Total Project Weight:** 6% of Final Grade  
**Due Date:** End of Week 4 (Sunday, 23:59 GT)

---

## 🧩 Task Summaries

### **Task 1: Python Data Structures & Control Flow**
A student performance analysis system built using pure Python.

**Key Features**
- `students` dictionary structure storing names, scores, and attendance.
- Functions for:
  - Calculating averages and assigning grades.
  - Determining pass/fail eligibility.
  - Ranking top performers.
  - Generating class reports and grade distributions.
- Outputs:  
  - Course summary  
  - Top 5 students with grades  
  - Failed students with reasons  
  - Grade count summary

---

### **Task 2: NumPy Arrays & Operations**
Comprehensive exercises demonstrating mastery of NumPy fundamentals.

**Highlights**
- **Array Creation:**  
  - Temperature dataset (365×5)  
  - Sales matrix (12×4)  
  - Identity and evenly spaced arrays  
- **Indexing & Slicing:**  
  - Extract months, quarters, weekends, and specific indices  
- **Boolean & Fancy Indexing:**  
  - Hot/cold day detection, comfortable day masks, replacements  
- **Mathematical Analysis:**  
  - Mean, median, std, correlation, percentiles, moving averages  
- **Sales Analytics:**  
  - Category totals, averages, best month/category discovery

---

### **Task 3: Applied Data Analysis — Fitness Tracking Simulation**
A full data analysis pipeline using **NumPy only** — simulating 100 users’ fitness activity over 90 days.

**Dataset**
- Shape: `(100, 90, 4)` → users × days × metrics  
- Metrics:  
  - Daily steps (2000–15000)  
  - Calories (1500–3500)  
  - Active minutes (20–180)  
  - Average heart rate (60–120)

**Data Preparation**
- Introduced 5% missing values (equipment failure).  
- Added 2% outliers with extreme values.  
- Created metadata array for users: `[user_id, age (18–70), gender (0/1)]`.

**Data Cleaning**
- Implemented:
  - `handle_missing(data)` → fills NaN with column mean.  
  - `remove_outliers(data, metric_index)` → uses IQR to detect outliers and replace with median.
- Cleaning pipeline ensures no NaNs remain.

**Analysis Performed**
- **User Behavior Patterns:**  
  Average metrics, top 10 active users, consistency ranking, activity-level classification.
- **Temporal Trends:**  
  Weekly averages, 7-day rolling means, linear trend detection, month-over-month growth.
- **Correlations & Insights:**  
  4×4 correlation matrix, age/activity relationship, gender comparison, and weighted health score.
- **Goal Achievement:**  
  Computed daily goal success rates (steps≥8000, calories≥2000, minutes≥60)  
  → Identified users meeting all goals ≥80% of days.

---

## 📊 Results Summary

| Category | Key Insight |
|-----------|--------------|
| Average daily steps | ≈ 8,000–9,000 |
| Correlation (steps vs active minutes) | Strong positive |
| Age vs activity | Mild negative correlation |
| Gender comparison | Slightly higher male average steps |
| Consistent achievers | ~15–20 users meet all goals ≥80% days |
| Trend | Moderate increase in population-wide activity over 90 days |

---

## 🧠 Key Insights

- 7-day moving averages reveal cyclical weekly patterns (likely weekday/weekend effects).  
- Active minutes and calories are tightly linked with daily steps.  
- Heart rate shows weaker correlation due to physiological variation.  
- Older users are slightly less active overall.  
- A “Health Score” combining z-scored metrics offers a good holistic measure.

---

## 💡 Recommendations

### **For Users**
- Maintain steady habits instead of spikes in activity.  
- Focus on meeting at least two metrics daily to improve consistency.  

### **For the Company**
- Implement in-app weekly summaries with visualized trends.  
- Introduce streak rewards and dynamic daily goals to boost engagement.  

### **For Marketing**
- Target medium-level users (25–75th percentile) with activity challenges.  
- Re-engage low-activity users using simplified mini-goals and motivational nudges.  

---

## ⚙️ Instructions to Run

1. Clone the repository or download the project folder.  
2. Ensure Python ≥ 3.9 and NumPy ≥ 1.24.3 are installed.  
3. Run the file:
   ```bash
   python task1.py
   python task2.py
   python task3.py
   
