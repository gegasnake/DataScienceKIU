# =========================================================
# Task 3 (2.3): Business Insights & Recommendations
# Part A: Executive Summary (NON-TECHNICAL)
# =========================================================
#
# PROBLEM STATEMENT
# ---------------------------------------------------------
# This project addresses the business problem of customer churn
# and customer segmentation in an e-commerce company.
# Customer churn directly reduces revenue, while acquiring new
# customers is more expensive than retaining existing ones.
# Additionally, treating all customers the same leads to
# inefficient marketing spending and missed personalization
# opportunities. Understanding which customers are likely to
# churn and how customers differ in behavior is critical for
# improving retention and profitability.
#
# APPROACH
# ---------------------------------------------------------
# We analyzed a dataset of 1,000 e-commerce customers containing
# demographic information, purchase behavior, engagement metrics,
# satisfaction scores, and loyalty indicators.
# Two machine learning approaches were applied:
# 1) Classification to predict whether a customer is likely to churn.
# 2) Clustering to group customers into distinct behavioral segments.
# Multiple models were tested for churn prediction, and K-Means
# clustering was used to identify natural customer segments.
#
# KEY FINDINGS
# ---------------------------------------------------------
# - Approximately 52% of customers have churned, indicating a
#   significant retention challenge.
# - Customers with low engagement (fewer visits, lower email open
#   rates) and weak recent activity (longer time since last purchase)
#   are more likely to churn.
# - Satisfaction-related metrics such as Satisfaction Score and NPS
#   are strong indicators of churn risk.
# - Clustering revealed distinct customer segments, including
#   high-value loyal customers, price-sensitive shoppers, and
#   at-risk customers with low satisfaction or high returns.
# - Certain segments show much higher churn rates, making them
#   priority targets for retention strategies.
#
# BOTTOM LINE (EXECUTIVE TAKEAWAY)
# ---------------------------------------------------------
# Customer churn is both predictable and actionable.
# The company should focus retention efforts on high-risk customer
# segments by improving customer experience, increasing engagement,
# and offering targeted incentives.
# Using segment-based retention and marketing strategies will help
# retain high-value customers while reducing unnecessary marketing
# costs and improving overall business performance.
#
# =========================================================
# ---------------------------------------------------------
# FOR CLASSIFICATION (Churn Prediction)
# ---------------------------------------------------------

# 1) CHURN DRIVERS
# - Main churn predictors (from feature importance / model coefficients):
#   * Longer time since last purchase (Days_Since_Last_Purchase) -> higher churn likelihood
#   * Higher cart abandonment (Cart_Abandonment_Rate) -> higher churn likelihood
#   * Lower satisfaction / loyalty signals (Satisfaction_Score, NPS, Loyalty_Points) -> higher churn likelihood
#   * Lower engagement (Email_Open_Rate, Visits_Per_Month, Product_Views_Per_Visit) -> higher churn likelihood
#   * Higher returns and complaints (Returns_Rate, Complaints, Customer_Service_Contacts) -> higher churn likelihood
#
# - Surprising findings (examples you can mention if they appear in your importance list):
#   * Some "high-activity" users may still churn if satisfaction is low (high visits but low satisfaction).
#   * Discounts can be double-edged: heavy discount usage may indicate price sensitivity and weak loyalty.
#
# - Typical profile of a churning customer:
#   * Has not purchased recently (high Days_Since_Last_Purchase)
#   * Shows weak engagement (low Email_Open_Rate / low Visits_Per_Month)
#   * Has lower satisfaction or advocacy (low Satisfaction_Score / low NPS)
#   * Often exhibits friction behaviors (high Cart_Abandonment_Rate, higher returns, more complaints)

# 2) MODEL PERFORMANCE
# - Best model accuracy:
#   * Report your best model's Accuracy from the comparison table (Task 2.2).
# - Precision/Recall tradeoff:
#   * Precision answers: "When we flag someone as likely to churn, how often are we correct?"
#   * Recall answers: "Out of all churners, how many did we catch?"
#   * For retention, recall is often more important (missing churners is costly),
#     but precision matters to avoid wasting retention budget on low-risk customers.
# - Can the company trust predictions?
#   * If ROC-AUC is meaningfully above 0.5 (e.g., 0.70+), the model has good discrimination.
#   * Trust is highest when the model is stable across runs and business logic supports drivers.
#   * Predictions should be used as a prioritization tool (who to contact first), not as absolute truth.

# 3) AT-RISK CUSTOMERS
# - How many customers are predicted to churn?
#   * Use your model predictions on the full dataset (or on current active customers).
#   * Count predicted churners: sum(predicted == 1).
# - Potential revenue at risk:
#   * Estimate using Average Order Value (Avg_Order_Value) or Total_Amount_Spent.
#   * A simple estimate: predicted_churners * Avg_Order_Value
#     or predicted_churners * expected_monthly_spend (if available).
# - Highest risk characteristics:
#   * High Days_Since_Last_Purchase + high Cart_Abandonment_Rate
#   * Low Satisfaction_Score/NPS
#   * Low Email_Open_Rate / low Visits_Per_Month
#   * High Returns_Rate and more Complaints/Service contacts

# ---------------------------------------------------------
# FOR CLUSTERING (Customer Segmentation)
# ---------------------------------------------------------

# 1) SEGMENT PROFILES
# - Describe each segment using the cluster profile table (means per cluster).
# - For each cluster include:
#   * Size: number of customers in the segment
#   * Value: average Total_Amount_Spent and Total_Purchases (or Avg_Order_Value)
#   * Engagement: Visits_Per_Month, Email_Open_Rate, Time_Per_Visit_Minutes
#   * Satisfaction/Loyalty: Satisfaction_Score, NPS, Loyalty_Points
#   * Risk signals: Returns_Rate, Cart_Abandonment_Rate, Complaints
# - Distinct behaviors:
#   * Example: "High-value loyalists buy often, spend more, and have higher satisfaction."
#   * Example: "Price-sensitive shoppers use discounts heavily and may have weaker loyalty."

# 2) SEGMENT OPPORTUNITIES
# - Highest lifetime value segment:
#   * Typically the cluster with highest Total_Amount_Spent and high repeat purchases.
#   * Action: VIP perks, referral programs, early access offers.
# - Most engaged segment:
#   * High Visits_Per_Month and Email_Open_Rate, strong interaction signals.
#   * Action: personalization, cross-sell/upsell, content recommendations.
# - Underserved segments:
#   * Example: high engagement but low conversions (many visits, low purchases).
#   * Action: reduce checkout friction, targeted first-purchase discounts, better product pages.

# 3) SEGMENT RISKS
# - Warning sign segments:
#   * Low Satisfaction/NPS clusters
#   * High Cart_Abandonment_Rate clusters
#   * High Returns_Rate and Complaints clusters
# - High churn segments (optional bonus if you computed churn per cluster):
#   * Identify which clusters have the highest churn rate.
#   * These segments should be top priority for retention.
# - Where to focus retention:
#   * Prioritize clusters that are both high value AND high churn risk.
#   * For low-value but high-risk segments, use automated low-cost interventions
#     (email sequences, cart recovery, small discounts) instead of manual outreach.

# =========================================================
# ---------------------------------------------------------
# 1) IMMEDIATE ACTIONS (NEXT 30 DAYS)
# Prioritized by impact + feasibility
# ---------------------------------------------------------

# Action 1 (High impact, High feasibility):
# Launch a "Win-back" retention campaign targeting customers who show inactivity.
# - Target rule example: Days_Since_Last_Purchase > 90 (or top 20% highest values)
# - Message: personalized email + small limited-time incentive (5–10% discount)
# - Goal: reactivate customers before they fully churn

# Action 2 (High impact, Medium feasibility):
# Reduce cart abandonment with an automated cart recovery flow.
# - Target rule example: Cart_Abandonment_Rate high (top 25%) OR cart not purchased within 24 hours
# - Intervention: reminder email/SMS + simplified checkout + free shipping threshold
# - Goal: convert “almost-buyers” who are at high churn risk

# Action 3 (Medium impact, High feasibility):
# Proactive customer support outreach for dissatisfaction signals.
# - Target rule example: Satisfaction_Score low (bottom 20%) OR NPS < 0 OR high Complaints/Service contacts
# - Intervention: apology + fast support + issue resolution + credit/refund policy clarity
# - Goal: prevent churn driven by negative experiences

# Action 4 (Medium impact, High feasibility):
# Re-engagement content for low engagement users.
# - Target rule example: Email_Open_Rate low (bottom 25%) AND Visits_Per_Month low
# - Intervention: personalized recommendations, browse-based product suggestions, “new arrivals”
# - Goal: rebuild habit/interest without heavy discounts

# ---------------------------------------------------------
# 2) STRATEGIC INITIATIVES (NEXT 6 MONTHS)
# ---------------------------------------------------------

# Strategy 1: Loyalty program upgrades (focus on high-value segments)
# - Improve tiers, benefits, and reward redemption simplicity
# - Add referral bonuses and “early access” benefits for top members
# - Reason: Loyal/high-spend customers are the most profitable to retain

# Strategy 2: Reduce returns + improve product trust (focus on high-return segments)
# - Better size guides, clearer descriptions, stronger product QA
# - Optimize categories with highest returns using data-driven fixes
# - Reason: High Returns_Rate often correlates with dissatisfaction and churn

# Strategy 3: Checkout + UX improvements (focus on browsers / cart abandoners)
# - Streamline checkout steps, enable guest checkout, improve payment flexibility
# - Add transparent shipping/return info earlier in funnel
# - Reason: Friction increases abandonment and reduces conversion/retention

# ---------------------------------------------------------
# 3) PERSONALIZED APPROACHES
# ---------------------------------------------------------

# A) If using CLASSIFICATION (churn risk levels)
# - Low Risk (prob < 0.30):
#   * Keep engaged with normal newsletters, recommendations, loyalty reminders
#   * Goal: maintain relationship at low cost
#
# - Medium Risk (0.30 <= prob < 0.70):
#   * Send targeted offers based on favorite category + limited-time coupons
#   * Use cart recovery + browse retargeting
#   * Goal: prevent escalation to high risk
#
# - High Risk (prob >= 0.70):
#   * Stronger intervention: support outreach + win-back incentive + personalized message
#   * If high value: assign human agent / concierge support
#   * Goal: save customers most likely to churn

# B) If using CLUSTERING (segment-specific strategies)
# Example segments (adjust names to your clusters):
# - "High-Value Loyalists":
#   * VIP perks, early access launches, referral rewards, premium support
# - "Price-Sensitive Deal Seekers":
#   * Promo calendars, bundles, threshold discounts (avoid constant deep discounts)
# - "Browsers (High Visits, Low Spend)":
#   * Improve conversion: checkout UX, personalized recommendations, first-purchase coupon
# - "Low-Satisfaction / At-Risk":
#   * Fix pain points: proactive support, issue resolution, trust-building messaging
# - "High-Return / At-Risk":
#   * Reduce returns: product fit tools, category-level improvements, clearer policies

# ---------------------------------------------------------
# 4) ROI ESTIMATION (SHOW CALCULATIONS)
# Use your model outputs for a realistic number.
# Replace the variables below with values from your results.
# ---------------------------------------------------------

# Example ROI method:
# - Let N_at_risk = number of customers predicted to churn (model predicts 1)
# - Let retention_rate = expected % saved due to interventions (e.g., 20%)
# - Let avg_value = average revenue per customer (choose one):
#     * Avg_Order_Value
#     * Total_Amount_Spent / Account_Age (if you estimate monthly spend)
#
# Example calculation (fill with your numbers):
# saved_customers = N_at_risk * retention_rate
# saved_revenue   = saved_customers * avg_value
#
# Example statement:
# "If we target at-risk customers and retain 20% of them, we save:
#  saved_revenue = N_at_risk × 0.20 × avg_value"

# ---------------------------------------------------------
# 5) IMPLEMENTATION PLAN
# Owners, resources, and success metrics
# ---------------------------------------------------------

# Ownership:
# - Data/Analytics Team:
#   * Maintain churn model + segment definitions + dashboards
#   * Deliver weekly at-risk lists and segment performance reporting
#
# - Marketing Team:
#   * Run retention campaigns (win-back, cart recovery, personalization)
#   * Own messaging, offers, and A/B testing
#
# - Product/Engineering Team:
#   * Improve checkout funnel, UX friction points, personalization features
#   * Deploy tracking and experimentation infrastructure
#
# - Customer Support / CX Team:
#   * Handle proactive outreach for low satisfaction and high complaint customers
#   * Document issues and feedback loops to product team

# Resources needed:
# - Email/SMS automation platform (campaign triggers)
# - Customer segmentation + churn-risk scoring pipeline (weekly/daily)
# - Dashboards for monitoring churn and retention KPIs
# - A/B testing capability for offers and messaging

# Success measurement (KPIs):
# - Churn rate reduction (overall and by segment)
# - Retention uplift for targeted group vs control group (A/B test)
# - Conversion rate improvements in cart recovery
# - Engagement metrics: email opens, visits per month
# - Customer satisfaction changes: Satisfaction_Score and NPS
# - Revenue impact: saved revenue from retained customers, CLV uplift

# =========================================================