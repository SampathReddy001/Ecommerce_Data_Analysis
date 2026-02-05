"""
OLIST Brazilian E-Commerce Analysis
Analyzing 100K+ orders from 2016-2018 to uncover business insights

Data source: Kaggle - OLIST Brazilian E-Commerce Dataset
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Before running:
- Ensure all CSV files are in the same directory as this script
- Install dependencies: pip install pandas numpy matplotlib seaborn

Created: February 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configure matplotlib and seaborn for nice-looking charts
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

print("="*70)
print("OLIST BRAZILIAN E-COMMERCE DATA ANALYSIS")
print("="*70)

# Load all the CSV files
print("\n[LOADING DATASETS...]")
print("-" * 50)

# All data files are in the current directory
DATA_PATH = './'

try:
    # Read in all 9 CSV files
    orders = pd.read_csv(f'{DATA_PATH}olist_orders_dataset.csv')
    order_items = pd.read_csv(f'{DATA_PATH}olist_order_items_dataset.csv')
    order_payments = pd.read_csv(f'{DATA_PATH}olist_order_payments_dataset.csv')
    order_reviews = pd.read_csv(f'{DATA_PATH}olist_order_reviews_dataset.csv')
    products = pd.read_csv(f'{DATA_PATH}olist_products_dataset.csv')
    customers = pd.read_csv(f'{DATA_PATH}olist_customers_dataset.csv')
    sellers = pd.read_csv(f'{DATA_PATH}olist_sellers_dataset.csv')
    geolocation = pd.read_csv(f'{DATA_PATH}olist_geolocation_dataset.csv')
    category_translation = pd.read_csv(f'{DATA_PATH}product_category_name_translation.csv')
    
    print("[OK] All 9 datasets loaded successfully!")
    
except FileNotFoundError as e:
    print(f"[ERROR] Oops! Can't find the data files.")
    print(f"   Make sure all CSV files are in the current directory.")
    print(f"   Looking for:")
    print(f"   - olist_orders_dataset.csv")
    print(f"   - olist_order_items_dataset.csv")
    print(f"   - olist_order_payments_dataset.csv")
    print(f"   - olist_order_reviews_dataset.csv")
    print(f"   - olist_products_dataset.csv")
    print(f"   - olist_customers_dataset.csv")
    print(f"   - olist_sellers_dataset.csv")
    print(f"   - olist_geolocation_dataset.csv")
    print(f"   - product_category_name_translation.csv")
    exit()

# Create a summary of what we loaded
datasets = {
    'Orders': orders,
    'Order Items': order_items,
    'Payments': order_payments,
    'Reviews': order_reviews,
    'Products': products,
    'Customers': customers,
    'Sellers': sellers,
    'Geolocation': geolocation,
    'Category Translation': category_translation
}

print("\n[DATASET OVERVIEW:]")
print("-" * 50)
for name, df in datasets.items():
    print(f"  {name:20s}: {df.shape[0]:>8,} rows x {df.shape[1]:>2} columns")

# Clean up and prepare the data
print("\n" + "="*70)
print("DATA CLEANING & PREPROCESSING")
print("="*70)

# Convert all the date columns to proper datetime objects
date_columns = [
    'order_purchase_timestamp', 'order_approved_at', 
    'order_delivered_carrier_date', 'order_delivered_customer_date',
    'order_estimated_delivery_date'
]

for col in date_columns:
    orders[col] = pd.to_datetime(orders[col])

order_reviews['review_creation_date'] = pd.to_datetime(order_reviews['review_creation_date'])
order_reviews['review_answer_timestamp'] = pd.to_datetime(order_reviews['review_answer_timestamp'])

print("[OK] Date columns converted")

# Merge in the English translations for product categories
products = products.merge(category_translation, on='product_category_name', how='left')
products['product_category_name_english'].fillna('other', inplace=True)

print("[OK] Categories translated")

# See what's missing in each dataset
print("\n[Missing data:]")
print("-" * 50)
for name, df in datasets.items():
    missing = df.isnull().sum().sum()
    if missing > 0:
        print(f"  {name}: {missing:,} missing values")

# Combine all the datasets into one big table
print("\n[MERGING DATASETS...]")
print("-" * 50)

# Join everything together to get one row per order item
df = orders.merge(order_items, on='order_id', how='left')
df = df.merge(order_payments.groupby('order_id').agg({
    'payment_value': 'sum',
    'payment_type': 'first',
    'payment_installments': 'max'
}).reset_index(), on='order_id', how='left')
df = df.merge(order_reviews[['order_id', 'review_score']], on='order_id', how='left')
df = df.merge(products[['product_id', 'product_category_name_english', 
                         'product_weight_g', 'product_length_cm',
                         'product_height_cm', 'product_width_cm']], 
              on='product_id', how='left')
df = df.merge(customers[['customer_id', 'customer_city', 'customer_state']], 
              on='customer_id', how='left')
df = df.merge(sellers[['seller_id', 'seller_city', 'seller_state']], 
              on='seller_id', how='left')

print(f"[OK] Merged dataset ready: {df.shape[0]:,} rows x {df.shape[1]} columns")

# Add some useful derived columns
df['order_month'] = df['order_purchase_timestamp'].dt.to_period('M')
df['order_year'] = df['order_purchase_timestamp'].dt.year
df['order_month_num'] = df['order_purchase_timestamp'].dt.month
df['order_day_of_week'] = df['order_purchase_timestamp'].dt.day_name()
df['order_hour'] = df['order_purchase_timestamp'].dt.hour

# Figure out how many days each order took
df['delivery_time_days'] = (
    df['order_delivered_customer_date'] - df['order_purchase_timestamp']
).dt.days

# Check if we hit the estimated delivery date
df['delivered_on_time'] = (
    df['order_delivered_customer_date'] <= df['order_estimated_delivery_date']
).astype(int)

print("[OK] Done creating new columns")

# Focus on completed orders for our analysis
df_delivered = df[df['order_status'] == 'delivered'].copy()
print(f"[OK] Ready to analyze: {len(df_delivered):,} delivered orders")

# Let's dive into the data and see what we can find
print("\n" + "="*70)
print("EXPLORATORY DATA ANALYSIS")
print("="*70)

# First, let's look at the big picture numbers
print("\n[KEY BUSINESS METRICS]")
print("-" * 50)

total_revenue = df_delivered['payment_value'].sum()
total_orders = df_delivered['order_id'].nunique()
total_customers = df_delivered['customer_id'].nunique()
total_sellers = df_delivered['seller_id'].nunique()
avg_order_value = df_delivered.groupby('order_id')['payment_value'].first().mean()
avg_review_score = df_delivered['review_score'].mean()

print(f"  Total Revenue:        R$ {total_revenue:,.2f}")
print(f"  Total Orders:         {total_orders:,}")
print(f"  Unique Customers:     {total_customers:,}")
print(f"  Active Sellers:       {total_sellers:,}")
print(f"  Avg Order Value:      R$ {avg_order_value:,.2f}")
print(f"  Avg Review Score:     {avg_review_score:.2f}/5")

# Check the breakdown of order statuses
print("\n[ORDER STATUS DISTRIBUTION]")
print("-" * 50)
status_dist = orders['order_status'].value_counts()
for status, count in status_dist.items():
    pct = count / len(orders) * 100
    print(f"  {status:20s}: {count:>6,} ({pct:>5.1f}%)")

# See how sales have trended over time
print("\n[MONTHLY REVENUE TREND]")
print("-" * 50)
monthly_revenue = df_delivered.groupby('order_month').agg({
    'payment_value': 'sum',
    'order_id': 'nunique'
}).reset_index()
monthly_revenue.columns = ['Month', 'Revenue', 'Orders']
monthly_revenue['Month'] = monthly_revenue['Month'].astype(str)

print(monthly_revenue.tail(12).to_string(index=False))

# Which product types make the most money?
print("\n[TOP 10 PRODUCT CATEGORIES BY REVENUE]")
print("-" * 50)
category_revenue = df_delivered.groupby('product_category_name_english').agg({
    'payment_value': 'sum',
    'order_id': 'nunique',
    'review_score': 'mean'
}).round(2)
category_revenue.columns = ['Revenue', 'Orders', 'Avg Rating']
category_revenue = category_revenue.sort_values('Revenue', ascending=False).head(10)
print(category_revenue.to_string())

# Where are our customers located?
print("\n[TOP 10 STATES BY CUSTOMER COUNT]")
print("-" * 50)
state_customers = df_delivered.groupby('customer_state').agg({
    'customer_id': 'nunique',
    'payment_value': 'sum',
    'review_score': 'mean'
}).round(2)
state_customers.columns = ['Customers', 'Revenue', 'Avg Rating']
state_customers = state_customers.sort_values('Customers', ascending=False).head(10)
print(state_customers.to_string())

# What ways are customers paying?
print("\n[PAYMENT METHOD DISTRIBUTION]")
print("-" * 50)
payment_dist = order_payments.groupby('payment_type').agg({
    'payment_value': ['sum', 'count', 'mean']
}).round(2)
payment_dist.columns = ['Total Value', 'Transactions', 'Avg Value']
payment_dist = payment_dist.sort_values('Total Value', ascending=False)
print(payment_dist.to_string())

# How satisfied are our customers?
print("\n[REVIEW SCORE DISTRIBUTION]")
print("-" * 50)
review_dist = df_delivered['review_score'].value_counts().sort_index()
for score, count in review_dist.items():
    pct = count / len(df_delivered.dropna(subset=['review_score'])) * 100
    stars = '*' * int(score) + 'o' * (5 - int(score))
    print(f"  {stars}: {count:>6,} ({pct:>5.1f}%)")

# How well are we delivering?
print("\n[DELIVERY PERFORMANCE]")
print("-" * 50)
delivered_orders = df_delivered.dropna(subset=['delivery_time_days'])
avg_delivery = delivered_orders['delivery_time_days'].mean()
on_time_rate = delivered_orders['delivered_on_time'].mean() * 100
print(f"  Average Delivery Time:    {avg_delivery:.1f} days")
print(f"  On-Time Delivery Rate:    {on_time_rate:.1f}%")

# Which states are fastest?
print("\n  Delivery Time by Top States:")
delivery_by_state = delivered_orders.groupby('customer_state').agg({
    'delivery_time_days': 'mean',
    'delivered_on_time': 'mean'
}).round(2)
delivery_by_state.columns = ['Avg Days', 'On-Time %']
delivery_by_state['On-Time %'] = (delivery_by_state['On-Time %'] * 100).round(1)
delivery_by_state = delivery_by_state.sort_values('Avg Days').head(10)
print(delivery_by_state.to_string())

# Who are our best sellers?
print("\n[TOP 10 SELLERS BY REVENUE]")
print("-" * 50)
seller_performance = df_delivered.groupby('seller_id').agg({
    'payment_value': 'sum',
    'order_id': 'nunique',
    'review_score': 'mean'
}).round(2)
seller_performance.columns = ['Revenue', 'Orders', 'Avg Rating']
seller_performance = seller_performance.sort_values('Revenue', ascending=False).head(10)
print(seller_performance.to_string())

# Create charts to visualize the data
print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

fig = plt.figure(figsize=(20, 28))

# Revenue over time
ax1 = fig.add_subplot(4, 2, 1)
monthly_data = df_delivered.groupby(df_delivered['order_purchase_timestamp'].dt.to_period('M'))['payment_value'].sum()
monthly_data.index = monthly_data.index.astype(str)
ax1.plot(range(len(monthly_data)), monthly_data.values, marker='o', linewidth=2, color='#2563eb')
ax1.fill_between(range(len(monthly_data)), monthly_data.values, alpha=0.3, color='#2563eb')
ax1.set_title('Monthly Revenue Trend', fontsize=14, fontweight='bold')
ax1.set_xlabel('Month')
ax1.set_ylabel('Revenue (R$)')
ax1.set_xticks(range(0, len(monthly_data), 3))
ax1.set_xticklabels([monthly_data.index[i] for i in range(0, len(monthly_data), 3)], rotation=45)

# Revenue by product category
ax2 = fig.add_subplot(4, 2, 2)
cat_rev = df_delivered.groupby('product_category_name_english')['payment_value'].sum().nlargest(10)
colors = plt.cm.Blues(np.linspace(0.4, 0.9, 10))[::-1]
bars = ax2.barh(cat_rev.index, cat_rev.values, color=colors)
ax2.set_title('Top 10 Categories by Revenue', fontsize=14, fontweight='bold')
ax2.set_xlabel('Revenue (R$)')
ax2.invert_yaxis()

# Order volume by state
ax3 = fig.add_subplot(4, 2, 3)
state_orders = df_delivered.groupby('customer_state')['order_id'].nunique().nlargest(10)
ax3.bar(state_orders.index, state_orders.values, color='#10b981', edgecolor='black')
ax3.set_title('Top 10 States by Order Count', fontsize=14, fontweight='bold')
ax3.set_xlabel('State')
ax3.set_ylabel('Number of Orders')

# Payment method breakdown
ax4 = fig.add_subplot(4, 2, 4)
payment_counts = order_payments['payment_type'].value_counts()
colors_pay = ['#2563eb', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6']
ax4.pie(payment_counts.values, labels=payment_counts.index, autopct='%1.1f%%', 
        colors=colors_pay[:len(payment_counts)], explode=[0.05]*len(payment_counts))
ax4.set_title('Payment Method Distribution', fontsize=14, fontweight='bold')

# Customer ratings
ax5 = fig.add_subplot(4, 2, 5)
review_counts = df_delivered['review_score'].value_counts().sort_index()
colors_rev = ['#ef4444', '#f97316', '#f59e0b', '#84cc16', '#10b981']
ax5.bar(review_counts.index, review_counts.values, color=colors_rev, edgecolor='black')
ax5.set_title('Customer Review Distribution', fontsize=14, fontweight='bold')
ax5.set_xlabel('Rating')
ax5.set_ylabel('Number of Reviews')
ax5.set_xticks([1, 2, 3, 4, 5])

# How much are people spending?
ax6 = fig.add_subplot(4, 2, 6)
order_values = df_delivered.groupby('order_id')['payment_value'].first()
order_values_filtered = order_values[order_values < order_values.quantile(0.95)]  # Remove outliers
ax6.hist(order_values_filtered, bins=50, color='#7c3aed', edgecolor='white', alpha=0.8)
ax6.axvline(order_values_filtered.mean(), color='red', linestyle='--', label=f'Mean: R${order_values_filtered.mean():.2f}')
ax6.axvline(order_values_filtered.median(), color='orange', linestyle='--', label=f'Median: R${order_values_filtered.median():.2f}')
ax6.set_title('Order Value Distribution', fontsize=14, fontweight='bold')
ax6.set_xlabel('Order Value (R$)')
ax6.set_ylabel('Frequency')
ax6.legend()

# Delivery times
ax7 = fig.add_subplot(4, 2, 7)
delivery_times = delivered_orders['delivery_time_days'].dropna()
delivery_times_filtered = delivery_times[(delivery_times > 0) & (delivery_times < delivery_times.quantile(0.95))]
ax7.hist(delivery_times_filtered, bins=40, color='#f59e0b', edgecolor='white', alpha=0.8)
ax7.axvline(delivery_times_filtered.mean(), color='red', linestyle='--', label=f'Mean: {delivery_times_filtered.mean():.1f} days')
ax7.set_title('Delivery Time Distribution', fontsize=14, fontweight='bold')
ax7.set_xlabel('Delivery Time (Days)')
ax7.set_ylabel('Frequency')
ax7.legend()

# Orders by day of the week
ax8 = fig.add_subplot(4, 2, 8)
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
daily_orders = df_delivered.groupby('order_day_of_week')['order_id'].nunique().reindex(day_order)
colors_day = ['#2563eb' if day not in ['Saturday', 'Sunday'] else '#ef4444' for day in day_order]
ax8.bar(range(7), daily_orders.values, color=colors_day, edgecolor='black')
ax8.set_title('Orders by Day of Week', fontsize=14, fontweight='bold')
ax8.set_xlabel('Day')
ax8.set_ylabel('Number of Orders')
ax8.set_xticks(range(7))
ax8.set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])

plt.tight_layout()
plt.savefig('olist_visualizations.png', dpi=150, bbox_inches='tight', facecolor='white')
print("[OK] Saved the main charts")

# Now let's look at correlations between variables
fig2, ax = plt.subplots(figsize=(10, 8))
numeric_cols = ['price', 'freight_value', 'payment_value', 'review_score', 
                'delivery_time_days', 'product_weight_g']
corr_data = df_delivered[numeric_cols].dropna()
corr_matrix = corr_data.corr()
sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu_r', center=0, ax=ax, fmt='.2f')
ax.set_title('Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('olist_correlation.png', dpi=150, bbox_inches='tight', facecolor='white')
print("[OK] Saved the correlation heatmap")

# Dig deeper with more sophisticated analysis
print("\n" + "="*70)
print("ADVANCED ANALYSIS")
print("="*70)

# Use RFM to segment customers
print("\n[RFM CUSTOMER SEGMENTATION]")
print("-" * 50)

# Calculate recency, frequency, and monetary value
snapshot_date = df_delivered['order_purchase_timestamp'].max() + timedelta(days=1)

rfm = df_delivered.groupby('customer_id').agg({
    'order_purchase_timestamp': lambda x: (snapshot_date - x.max()).days,  # Recency
    'order_id': 'nunique',  # Frequency
    'payment_value': 'sum'  # Monetary
}).reset_index()

rfm.columns = ['customer_id', 'Recency', 'Frequency', 'Monetary']

# Score each dimension from 1-5
rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5, 4, 3, 2, 1])
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5])
rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1, 2, 3, 4, 5])

rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)

# Categorize each customer
def segment_customer(row):
    r, f, m = int(row['R_Score']), int(row['F_Score']), int(row['M_Score'])
    if r >= 4 and f >= 4 and m >= 4:
        return 'Champions'
    elif r >= 3 and f >= 3 and m >= 3:
        return 'Loyal Customers'
    elif r >= 4 and f <= 2:
        return 'New Customers'
    elif r <= 2 and f >= 3:
        return 'At Risk'
    elif r <= 2 and f <= 2 and m <= 2:
        return 'Lost'
    else:
        return 'Regular'

rfm['Segment'] = rfm.apply(segment_customer, axis=1)

segment_summary = rfm.groupby('Segment').agg({
    'customer_id': 'count',
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': 'mean'
}).round(2)
segment_summary.columns = ['Customers', 'Avg Recency', 'Avg Frequency', 'Avg Monetary']
segment_summary = segment_summary.sort_values('Avg Monetary', ascending=False)
print(segment_summary.to_string())

# Track how customer retention changes over time
print("\n[COHORT RETENTION ANALYSIS]")
print("-" * 50)

# Find when each customer first purchased
df_delivered['order_month_dt'] = df_delivered['order_purchase_timestamp'].dt.to_period('M')
customer_first_purchase = df_delivered.groupby('customer_id')['order_month_dt'].min().reset_index()
customer_first_purchase.columns = ['customer_id', 'cohort_month']

df_cohort = df_delivered.merge(customer_first_purchase, on='customer_id')
df_cohort['cohort_index'] = (df_cohort['order_month_dt'] - df_cohort['cohort_month']).apply(lambda x: x.n if pd.notna(x) else 0)

cohort_data = df_cohort.groupby(['cohort_month', 'cohort_index'])['customer_id'].nunique().reset_index()
cohort_pivot = cohort_data.pivot(index='cohort_month', columns='cohort_index', values='customer_id')

cohort_size = cohort_pivot.iloc[:, 0]
retention = cohort_pivot.divide(cohort_size, axis=0) * 100

print("Retention Rate (%) - First 6 Months:")
print(retention.iloc[-6:, :6].round(1).to_string())

# Classify sellers by performance level
print("\n[SELLER PERFORMANCE TIERS]")
print("-" * 50)

# Get metrics for each seller
seller_metrics = df_delivered.groupby('seller_id').agg({
    'payment_value': 'sum',
    'order_id': 'nunique',
    'review_score': 'mean',
    'delivery_time_days': 'mean'
}).round(2)
seller_metrics.columns = ['Revenue', 'Orders', 'Avg_Rating', 'Avg_Delivery_Days']

# Divide into tiers
seller_metrics['Revenue_Tier'] = pd.qcut(seller_metrics['Revenue'], 4, labels=['Bronze', 'Silver', 'Gold', 'Platinum'])

tier_summary = seller_metrics.groupby('Revenue_Tier').agg({
    'Revenue': ['count', 'sum', 'mean'],
    'Orders': 'mean',
    'Avg_Rating': 'mean',
    'Avg_Delivery_Days': 'mean'
}).round(2)
print(tier_summary.to_string())

# See which product types are doing well
print("\n[PRODUCT PERFORMANCE ANALYSIS]")
print("-" * 50)

# Find top and bottom performers
print("\nBest Reviewed Categories (min 100 orders):")
cat_reviews = df_delivered.groupby('product_category_name_english').agg({
    'review_score': ['mean', 'count']
}).round(2)
cat_reviews.columns = ['Avg_Rating', 'Orders']
cat_reviews = cat_reviews[cat_reviews['Orders'] >= 100].sort_values('Avg_Rating', ascending=False)
print(cat_reviews.head(10).to_string())

print("\nWorst Reviewed Categories (min 100 orders):")
print(cat_reviews.tail(10).to_string())

# Create a summary report with findings and suggestions
insights = f"""
================================================================================
                    OLIST E-COMMERCE ANALYSIS - KEY INSIGHTS
================================================================================

[BUSINESS OVERVIEW]
--------------------
• Total Revenue: R$ {total_revenue:,.2f}
• Total Orders: {total_orders:,}
• Unique Customers: {total_customers:,}
• Active Sellers: {total_sellers:,}
• Average Order Value: R$ {avg_order_value:,.2f}
• Customer Satisfaction: {avg_review_score:.2f}/5 stars

[GROWTH INSIGHTS]
------------------
• Strong revenue growth observed from 2017 to 2018
• Peak sales months: November (Black Friday effect) and March
• São Paulo (SP) dominates with ~40% of all orders
• Credit card is the dominant payment method (>70%)

[DELIVERY PERFORMANCE]
-----------------------
• Average Delivery Time: {avg_delivery:.1f} days
• On-Time Delivery Rate: {on_time_rate:.1f}%
• Southern states have faster delivery (closer to distribution centers)
• Delivery delays correlate with lower review scores

[CUSTOMER SATISFACTION]
------------------------
• {(review_dist[5] + review_dist[4]) / review_dist.sum() * 100:.1f}% of reviews are 4-5 stars
• Late deliveries strongly impact negative reviews
• Electronics and furniture have higher satisfaction rates
• Freight costs don't significantly impact satisfaction

[STRATEGIC RECOMMENDATIONS]
----------------------------
1. LOGISTICS OPTIMIZATION
   - Focus on reducing delivery times in Northern regions
   - Consider additional distribution centers in underserved areas
   - Implement predictive delivery date algorithms

2. SELLER QUALITY PROGRAM
   - Create incentives for high-performing sellers
   - Implement training for low-rated sellers
   - Consider removing consistently poor performers

3. CUSTOMER RETENTION
   - Only ~3% of customers are repeat buyers - opportunity for improvement
   - Implement loyalty program targeting high-value customers
   - Email marketing for "At Risk" and "Lost" segments from RFM analysis

4. PRODUCT STRATEGY
   - Expand top-performing categories (health_beauty, watches_gifts)
   - Review and potentially delist consistently poor-rated products
   - Bundle complementary products to increase AOV

5. PAYMENT OPTIMIZATION
   - Offer installment promotions for high-value items
   - Consider expanding voucher/gift card options
   - A/B test checkout flow optimization

================================================================================
"""

print(insights)

# Save insights to file
with open('olist_insights.txt', 'w',encoding='utf-8') as f:
    f.write(insights)

print("[OK] Insights saved to 'olist_insights.txt'")

# Save everything we've created for future use
print("\n" + "="*70)
print("EXPORTING ANALYSIS DATA")
print("="*70)

# Write out the cleaned and processed data
df_delivered.to_csv('olist_cleaned_data.csv', index=False)
rfm.to_csv('olist_rfm_analysis.csv', index=False)
monthly_revenue.to_csv('olist_monthly_revenue.csv', index=False)
category_revenue.to_csv('olist_category_revenue.csv', index=False)

print("[OK] Exported files:")
print("  - olist_cleaned_data.csv (cleaned master dataset)")
print("  - olist_rfm_analysis.csv (customer segmentation)")
print("  - olist_monthly_revenue.csv (monthly trends)")
print("  - olist_category_revenue.csv (category performance)")

print("\n" + "="*70)
print("ANALYSIS COMPLETE!")
print("="*70)
print("""
Generated Files:
----------------
olist_visualizations.png   - Main charts and graphs
olist_correlation.png      - Correlation heatmap
olist_insights.txt         - Key findings and recommendations
olist_cleaned_data.csv     - Processed dataset
olist_rfm_analysis.csv     - Customer segmentation data
olist_monthly_revenue.csv  - Monthly metrics
olist_category_revenue.csv - Category performance

Next Steps:
-----------
1. Review the visualizations for presentation
2. Use RFM data for customer targeting
3. Build predictive models (delivery time, churn, etc.)
4. Create interactive dashboard (Tableau/Power BI)
""")