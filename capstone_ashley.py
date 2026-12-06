"""
ISM2411 Capstone - Retail Sales Analysis 
Author: Ashley Tran
Date: December 6, 2026

Business Questions: 
1. Which product category generates the most revenue, and is it the same across all regions?
2. Do Corporate customers spend more per transaction than Consumers, and is it because they buy more items or more expensive items?
3. Which months have the highest sales revenue, and how do they compare to the average monthly revenue? 

AI Disclosure: I used ChatGPT for coding guidance, debugging, reviewing and organizing my analysis, reviewing my report for grammar and clarity, and assistance with GitHub.

"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD
DATA_FILE = "data/capstone_retail.csv"
df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
print(df["Unit Price"].head(20))
print(df["Product Category"].unique())
print(df["Region"].unique())
print(df["Customer Segment"].unique())
print("Duplicates:", df.duplicated().sum())

# Data quality issues: 
# 17 missing order dates
# 134 missing regions
# 107 missing quantities
# Prices have dollar signs and are stored as text 
# Product categories have typos and extra spaces
# Some product categories have different capitalization
# Quantity sold has an unrealistic value of 9999
# 40 duplicate rows
# 77 dates that could not be converted
# 148 negative prices representing returns

dates = pd.to_datetime(df["Order Date"], errors="coerce")
print("Invalid dates:", (dates.isna() & df["Order Date"].notna()).sum())

prices = df["Unit Price"].str.replace("$", "", regex=False)
prices = prices.str.replace(",", "",regex=False)
prices = pd.to_numeric(prices, errors="coerce")
print("Negative prices:", (prices < 0).sum())

# 2. CLEAN

# Standardize column names to make them easier to use
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Convert order dates to datetime
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

# Remove missing and invalid dates because we need dates to analyze sales over time
df = df.dropna(subset=["order_date"])

# Label missing regions as Unknown to keep the sales data
df["region"] = df["region"].fillna("Unknown")

# Remove dollar signs and commas so prices can be used in calculations
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)

# Remove negative prices because we are focusing on sales, not returns
df = df[df["unit_price"] >= 0]

# Fix capitalization and extra spaces in product categories
df["product_category"] = df["product_category"].str.strip().str.title()

# Check the cleaned categories and quantities
print(df["product_category"].unique())
print(df["quantity_sold"].value_counts().sort_index())

# Fix spelling errors in product categories
df["product_category"] = df["product_category"].replace({
    "Furnitu Re": "Furniture",
    "Electronix": "Electronics"
})

# Remove missing quantities because we cannot calculate revenue
df = df.dropna(subset=["quantity_sold"])

# Remove zero quantities and unrealistic quantities of 9999
df = df[(df["quantity_sold"] > 0) & (df["quantity_sold"] != 9999)]

# Remove duplicate rows to avoid counting sales twice
df = df.drop_duplicates()

# Check the cleaned data
print("Cleaned shape:", df.shape)
print(df["product_category"].unique())
print(df.isnull().sum())

# Verify the cleaned data
print("Remaining duplicates:", df.duplicated().sum())
print("Invalid dates:", df["order_date"].isna().sum())
print("Minimum quantity:", df["quantity_sold"].min())
print("Maximum quantity:", df["quantity_sold"].max())
print("Final data types:")
print(df.dtypes)

# 3. DERIVED COLUMNS 

# Calculate sales revenue for each order line 
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter 

print(df[["unit_price", "quantity_sold", "revenue"]].head())

# 4. DESCRIPTIVE SUMMARY
print("\nDescriptive stats(clean):")
print(df.describe())

print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# 5. BUSINESS QUESTION 1
# Which product generates the most revenue, and is it the same across all regions? 
print(df.groupby("product_category")["revenue"].sum())
print(df.groupby(["region", "product_category"])["revenue"].sum())

# Create a bar chart comparing revenue by category and region 
plt.figure(figsize=(12, 6))

sns.barplot(data=df, x="product_category", y="revenue", 
            hue="region", estimator="sum", errorbar=None)

plt.title("Total Revenue by Product Category and Region")
plt.xlabel("Product Category")
plt.ylabel("Total Revenue ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/revenue_by_category_region.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Electronics generated the most revenue at $795,944.51 and was the highest-revenue category across all four regions. 

# 6. BUSINESS QUESTION 2. 
# Do Corporate customers spend more per transaction than Consumers, 
# and is it because they buy more items or more expensive items? 

print(df.groupby("customer_segment")["revenue"].mean())
print(df.groupby("customer_segment")["quantity_sold"].mean())
print(df.groupby("customer_segment")["unit_price"].mean())

# Create bar charts comparing customer segments
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

sns.barplot(data=df, x="customer_segment", y="revenue", 
            errorbar=None, ax=axes[0])

axes[0].set_title("Average Revenue")
axes[0].set_xlabel("Customer Segment")
axes[0].set_ylabel("Average Revenue ($)")

sns.barplot(data=df, x="customer_segment", y="quantity_sold", 
            errorbar=None, ax=axes[1])
axes[1].set_title("Average Quantity Sold")
axes[1].set_xlabel("Customer Segment")
axes[1].set_ylabel("Average Quantity (Items)")

sns.barplot(data=df, x="customer_segment", y="unit_price",
            errorbar=None, ax=axes[2])
axes[2].set_title("Average Unit Price")
axes[2].set_xlabel("Customer Segment")
axes[2].set_ylabel("Average Unit Price ($)")

plt.tight_layout()
plt.savefig("charts/customer_segment_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# Findings: Corporate customers spend an average of $652.99 compared to $316.61 for Consumers. 
# The results suggest this is mainly because Corporate customers purchase more items, averaging 5.45 items compared
# to 2.58 for Consumers. Their average unit prices are similar at $195.31 and $192.39. 

# 7. BUSINESS QUESTION 3
# Which months have the highest sales revenue, and how do they compare to the average monthly revenue? 
monthly_revenue = df.groupby("month")["revenue"].sum()
print(monthly_revenue)
average_monthly_revenue = monthly_revenue.mean()
print("Average monthly revenue:", average_monthly_revenue)

# Create a line chart showing monthly revenue 
plt.figure(figsize=(10,6))

plt.plot(monthly_revenue.index, monthly_revenue.values,
         marker="o", label="Monthly Revenue")

plt.axhline(average_monthly_revenue, color="red", 
            linestyle="--", label="Average Monthly Revenue")

plt.title("Monthly Sales Revenue")
plt.xlabel("Month")
plt.ylabel("Total Revenue ($)")
plt.xticks(range(1, 13))
plt.legend()
plt.tight_layout()
plt.savefig("charts/monthly_revenue.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: November and December generated the highest revenue at $209,538.55 and $208,908.43.
# Both months were well above the monthly average at $163,015.98

# 8. SAVE CLEAN DATA

df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
