#!/usr/bin/env python3
"""
UK Train Rides Data Analysis
============================
Analyzes 31,653 train ticket transactions from Jan-Apr 2024.
Includes data cleaning, 3 visualizations, and exports cleaned data.

Source: Maven Analytics Data Playground
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Set up paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

# Ensure output directory exists
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# STYLING CONFIGURATION
# ============================================================================
plt.style.use('seaborn-v0_8-whitegrid')

# Modern color palette
COLORS = {
    'primary': '#2563EB',      # Blue
    'success': '#10B981',      # Green
    'warning': '#F59E0B',      # Amber
    'danger': '#EF4444',       # Red
    'secondary': '#6B7280',    # Gray
    'purple': '#8B5CF6',
    'pink': '#EC4899',
    'teal': '#14B8A6',
}

PALETTE = ['#2563EB', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6', '#EC4899', '#14B8A6']

# ============================================================================
# DATA LOADING AND CLEANING
# ============================================================================
print("=" * 60)
print("UK TRAIN RIDES DATA ANALYSIS")
print("=" * 60)

print("\n[1/5] Loading data...")
df = pd.read_csv(DATA_DIR / "railway.csv")
print(f"    Loaded {len(df):,} records with {len(df.columns)} columns")

print("\n[2/5] Cleaning data...")

# Rename columns for easier access
df.columns = [
    'transaction_id', 'date_of_purchase', 'time_of_purchase', 'purchase_type',
    'payment_method', 'railcard', 'ticket_class', 'ticket_type', 'price',
    'departure_station', 'arrival_destination', 'date_of_journey',
    'departure_time', 'arrival_time', 'actual_arrival_time', 'journey_status',
    'reason_for_delay', 'refund_request'
]

# Parse dates
df['date_of_purchase'] = pd.to_datetime(df['date_of_purchase'])
df['date_of_journey'] = pd.to_datetime(df['date_of_journey'])

# Parse times (handling the time strings)
def parse_time(time_str):
    """Parse time string to datetime.time object"""
    if pd.isna(time_str) or time_str == '':
        return None
    try:
        return datetime.strptime(str(time_str), '%H:%M:%S').time()
    except:
        return None

df['departure_time_parsed'] = df['departure_time'].apply(parse_time)
df['arrival_time_parsed'] = df['arrival_time'].apply(parse_time)
df['actual_arrival_time_parsed'] = df['actual_arrival_time'].apply(parse_time)

# Handle missing values
df['reason_for_delay'] = df['reason_for_delay'].fillna('N/A')
df['railcard'] = df['railcard'].fillna('None')

# Convert refund_request to boolean
df['refund_requested'] = df['refund_request'].map({'Yes': True, 'No': False})

# Create derived features
df['day_of_week'] = df['date_of_journey'].dt.day_name()
df['month'] = df['date_of_journey'].dt.month_name()
df['month_num'] = df['date_of_journey'].dt.month

# Create route column
df['route'] = df['departure_station'] + ' → ' + df['arrival_destination']

# Extract hour from departure time for peak/off-peak analysis
def get_hour(time_obj):
    if time_obj is not None:
        return time_obj.hour
    return None

df['departure_hour'] = df['departure_time_parsed'].apply(get_hour)

# Determine if peak hours (6-8am and 4-6pm on weekdays)
def is_peak_hour(row):
    if pd.isna(row['departure_hour']):
        return 'Unknown'
    hour = row['departure_hour']
    day = row['day_of_week']
    if day in ['Saturday', 'Sunday']:
        return 'Off-Peak (Weekend)'
    if (6 <= hour <= 8) or (16 <= hour <= 18):
        return 'Peak'
    return 'Off-Peak'

df['peak_category'] = df.apply(is_peak_hour, axis=1)

# Calculate delay duration (in minutes) for delayed trains
def calc_delay_minutes(row):
    if row['journey_status'] != 'Delayed':
        return 0
    if row['arrival_time_parsed'] is None or row['actual_arrival_time_parsed'] is None:
        return None
    scheduled = row['arrival_time_parsed']
    actual = row['actual_arrival_time_parsed']
    # Convert to minutes from midnight
    sched_mins = scheduled.hour * 60 + scheduled.minute
    actual_mins = actual.hour * 60 + actual.minute
    # Handle overnight journeys
    delay = actual_mins - sched_mins
    if delay < 0:  # Arrived next day
        delay += 24 * 60
    return delay

df['delay_minutes'] = df.apply(calc_delay_minutes, axis=1)

# Show data quality summary
print(f"    ✓ Parsed dates and times")
print(f"    ✓ Handled {df['reason_for_delay'].eq('N/A').sum():,} missing delay reasons")
print(f"    ✓ Created derived features: route, day_of_week, peak_category")
print(f"    ✓ Calculated delay durations")

# Data quality metrics
total_records = len(df)
delayed = (df['journey_status'] == 'Delayed').sum()
cancelled = (df['journey_status'] == 'Cancelled').sum()
on_time = (df['journey_status'] == 'On Time').sum()

print(f"\n    Data Summary:")
print(f"    - On Time: {on_time:,} ({on_time/total_records*100:.1f}%)")
print(f"    - Delayed: {delayed:,} ({delayed/total_records*100:.1f}%)")
print(f"    - Cancelled: {cancelled:,} ({cancelled/total_records*100:.1f}%)")

# ============================================================================
# VISUALIZATION 1: Journey Status Distribution with Delay Reasons
# ============================================================================
print("\n[3/5] Creating Visualization 1: Journey Status & Delay Reasons...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: Overall journey status distribution
status_counts = df['journey_status'].value_counts()
colors_status = [COLORS['success'], COLORS['warning'], COLORS['danger']]
explode = (0.02, 0.05, 0.05)

wedges, texts, autotexts = axes[0].pie(
    status_counts.values,
    labels=status_counts.index,
    autopct=lambda pct: f'{pct:.1f}%\n({int(pct/100*sum(status_counts)):,})',
    colors=colors_status,
    explode=explode,
    startangle=90,
    wedgeprops={'edgecolor': 'white', 'linewidth': 2},
    textprops={'fontsize': 11}
)
for autotext in autotexts:
    autotext.set_fontsize(10)
    autotext.set_fontweight('bold')

axes[0].set_title('Journey Status Distribution', fontsize=14, fontweight='bold', pad=20)

# Right: Delay reasons breakdown (only for delayed/cancelled trips)
delayed_df = df[df['journey_status'].isin(['Delayed', 'Cancelled'])]
delay_reasons = delayed_df['reason_for_delay'].value_counts().head(6)

bars = axes[1].barh(delay_reasons.index, delay_reasons.values, color=PALETTE[:len(delay_reasons)])

# Add value labels on bars
for bar, val in zip(bars, delay_reasons.values):
    width = bar.get_width()
    axes[1].text(width + 10, bar.get_y() + bar.get_height()/2,
                 f'{val:,} ({val/len(delayed_df)*100:.1f}%)',
                 va='center', fontsize=10, fontweight='bold')

axes[1].set_xlabel('Number of Incidents', fontsize=11)
axes[1].set_title('Reasons for Delays & Cancellations', fontsize=14, fontweight='bold', pad=20)
axes[1].set_xlim(0, max(delay_reasons.values) * 1.25)
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'viz_1_journey_status.png', dpi=150, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.close()
print(f"    ✓ Saved: output/viz_1_journey_status.png")

# ============================================================================
# VISUALIZATION 2: Revenue by Route & Ticket Type
# ============================================================================
print("\n[4/5] Creating Visualization 2: Revenue by Route & Ticket Type...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: Top 10 routes by revenue
route_revenue = df.groupby('route')['price'].agg(['sum', 'count']).reset_index()
route_revenue.columns = ['route', 'total_revenue', 'ticket_count']
route_revenue = route_revenue.sort_values('total_revenue', ascending=False).head(10)

bars = axes[0].barh(route_revenue['route'], route_revenue['total_revenue'], 
                    color=COLORS['primary'], alpha=0.85)

# Add value labels
for bar, val, count in zip(bars, route_revenue['total_revenue'], route_revenue['ticket_count']):
    width = bar.get_width()
    axes[0].text(width + 500, bar.get_y() + bar.get_height()/2,
                 f'£{val:,.0f} ({count:,} tickets)',
                 va='center', fontsize=9, fontweight='bold')

axes[0].set_xlabel('Total Revenue (£)', fontsize=11)
axes[0].set_title('Top 10 Routes by Revenue', fontsize=14, fontweight='bold', pad=20)
axes[0].set_xlim(0, route_revenue['total_revenue'].max() * 1.35)
axes[0].invert_yaxis()

# Right: Revenue breakdown by ticket type
ticket_revenue = df.groupby('ticket_type')['price'].agg(['sum', 'mean', 'count']).reset_index()
ticket_revenue.columns = ['ticket_type', 'total_revenue', 'avg_price', 'count']
ticket_revenue = ticket_revenue.sort_values('total_revenue', ascending=False)

# Custom order for ticket types
ticket_order = ['Anytime', 'Off-Peak', 'Advance']
ticket_revenue_ordered = ticket_revenue.set_index('ticket_type').reindex(ticket_order).reset_index()

x = range(len(ticket_revenue_ordered))
ticket_colors = [COLORS['danger'], COLORS['warning'], COLORS['success']]
bars = axes[1].bar(x, ticket_revenue_ordered['total_revenue'], color=ticket_colors, alpha=0.85)

# Add labels
for i, (bar, row) in enumerate(zip(bars, ticket_revenue_ordered.itertuples())):
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2, height + 5000,
                 f'£{height:,.0f}',
                 ha='center', va='bottom', fontsize=11, fontweight='bold')
    axes[1].text(bar.get_x() + bar.get_width()/2, height/2,
                 f'{row.count:,} tickets\nAvg: £{row.avg_price:.0f}',
                 ha='center', va='center', fontsize=9, color='white', fontweight='bold')

axes[1].set_xticks(x)
axes[1].set_xticklabels(ticket_revenue_ordered['ticket_type'], fontsize=11)
axes[1].set_ylabel('Total Revenue (£)', fontsize=11)
axes[1].set_title('Revenue by Ticket Type', fontsize=14, fontweight='bold', pad=20)
axes[1].set_ylim(0, ticket_revenue_ordered['total_revenue'].max() * 1.15)

# Add legend for pricing info
axes[1].annotate('Full price', (0, 0), fontsize=8, color=COLORS['secondary'])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'viz_2_revenue_routes.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print(f"    ✓ Saved: output/viz_2_revenue_routes.png")

# ============================================================================
# VISUALIZATION 3: Delay Trends Over Time
# ============================================================================
print("\n[5/5] Creating Visualization 3: Delay Trends Over Time...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Top Left: Daily delay rate trend
daily_stats = df.groupby(df['date_of_journey'].dt.date).agg({
    'transaction_id': 'count',
    'journey_status': lambda x: (x == 'Delayed').sum() + (x == 'Cancelled').sum()
}).reset_index()
daily_stats.columns = ['date', 'total', 'problems']
daily_stats['problem_rate'] = daily_stats['problems'] / daily_stats['total'] * 100

axes[0, 0].fill_between(range(len(daily_stats)), daily_stats['problem_rate'], 
                         alpha=0.3, color=COLORS['primary'])
axes[0, 0].plot(range(len(daily_stats)), daily_stats['problem_rate'], 
                color=COLORS['primary'], linewidth=2)
axes[0, 0].axhline(daily_stats['problem_rate'].mean(), color=COLORS['danger'], 
                   linestyle='--', linewidth=1.5, label=f"Average: {daily_stats['problem_rate'].mean():.1f}%")
axes[0, 0].set_title('Daily Delay/Cancellation Rate', fontsize=13, fontweight='bold', pad=15)
axes[0, 0].set_ylabel('Problem Rate (%)', fontsize=10)
axes[0, 0].set_xlabel('Days (Jan - Apr 2024)', fontsize=10)
axes[0, 0].legend(loc='upper right')
axes[0, 0].set_ylim(0, max(daily_stats['problem_rate']) * 1.2)

# Top Right: Delay rate by day of week
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
dow_stats = df.groupby('day_of_week').agg({
    'transaction_id': 'count',
    'journey_status': lambda x: (x == 'Delayed').sum() + (x == 'Cancelled').sum()
})
dow_stats['problem_rate'] = dow_stats['journey_status'] / dow_stats['transaction_id'] * 100
dow_stats = dow_stats.reindex(day_order)

bars = axes[0, 1].bar(range(7), dow_stats['problem_rate'], 
                      color=[COLORS['danger'] if x in ['Saturday', 'Sunday'] else COLORS['primary'] 
                             for x in day_order],
                      alpha=0.85)
axes[0, 1].set_xticks(range(7))
axes[0, 1].set_xticklabels([d[:3] for d in day_order], fontsize=10)
for bar, val in zip(bars, dow_stats['problem_rate']):
    axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    f'{val:.1f}%', ha='center', fontsize=9, fontweight='bold')
axes[0, 1].set_title('Delay Rate by Day of Week', fontsize=13, fontweight='bold', pad=15)
axes[0, 1].set_ylabel('Problem Rate (%)', fontsize=10)
axes[0, 1].axhline(dow_stats['problem_rate'].mean(), color=COLORS['secondary'], 
                   linestyle='--', alpha=0.7)

# Bottom Left: Monthly breakdown
month_order = ['January', 'February', 'March', 'April']
monthly_stats = df.groupby('month').agg({
    'transaction_id': 'count',
    'journey_status': lambda x: (x == 'Delayed').sum(),
    'price': 'sum'
})
monthly_stats['cancelled'] = df.groupby('month')['journey_status'].apply(lambda x: (x == 'Cancelled').sum())
monthly_stats = monthly_stats.reindex(month_order)

x = range(4)
width = 0.35

bars1 = axes[1, 0].bar([i - width/2 for i in x], monthly_stats['journey_status'], 
                        width, label='Delayed', color=COLORS['warning'], alpha=0.85)
bars2 = axes[1, 0].bar([i + width/2 for i in x], monthly_stats['cancelled'], 
                        width, label='Cancelled', color=COLORS['danger'], alpha=0.85)

axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels([m[:3] for m in month_order], fontsize=10)
axes[1, 0].set_title('Delays & Cancellations by Month', fontsize=13, fontweight='bold', pad=15)
axes[1, 0].set_ylabel('Number of Incidents', fontsize=10)
axes[1, 0].legend(loc='upper right')

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, height + 5,
                           f'{int(height)}', ha='center', fontsize=8, fontweight='bold')

# Bottom Right: Average delay duration by reason
delayed_only = df[df['journey_status'] == 'Delayed'].dropna(subset=['delay_minutes'])
if len(delayed_only) > 0:
    reason_delays = delayed_only.groupby('reason_for_delay')['delay_minutes'].agg(['mean', 'count'])
    reason_delays = reason_delays[reason_delays['count'] >= 10]  # Filter for significance
    reason_delays = reason_delays.sort_values('mean', ascending=True)
    
    bars = axes[1, 1].barh(reason_delays.index, reason_delays['mean'], 
                           color=PALETTE[:len(reason_delays)], alpha=0.85)
    
    for bar, (idx, row) in zip(bars, reason_delays.iterrows()):
        width = bar.get_width()
        axes[1, 1].text(width + 0.5, bar.get_y() + bar.get_height()/2,
                       f'{width:.0f} min (n={int(row["count"])})',
                       va='center', fontsize=9, fontweight='bold')
    
    axes[1, 1].set_xlabel('Average Delay (minutes)', fontsize=10)
    axes[1, 1].set_title('Average Delay Duration by Cause', fontsize=13, fontweight='bold', pad=15)
    axes[1, 1].set_xlim(0, reason_delays['mean'].max() * 1.35)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'viz_3_delay_trends.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print(f"    ✓ Saved: output/viz_3_delay_trends.png")

# ============================================================================
# SAVE CLEANED DATA
# ============================================================================
print("\n" + "=" * 60)
print("Saving cleaned dataset...")

# Select key columns for export
export_cols = [
    'transaction_id', 'date_of_purchase', 'date_of_journey', 'day_of_week', 'month',
    'purchase_type', 'payment_method', 'railcard', 'ticket_class', 'ticket_type',
    'price', 'route', 'departure_station', 'arrival_destination',
    'departure_hour', 'peak_category', 'journey_status', 'reason_for_delay',
    'delay_minutes', 'refund_requested'
]

df_export = df[export_cols]
df_export.to_csv(OUTPUT_DIR / 'cleaned_data.csv', index=False)
print(f"    ✓ Saved: output/cleaned_data.csv ({len(df_export):,} rows)")

# ============================================================================
# SUMMARY STATISTICS FOR NARRATIVE
# ============================================================================
print("\n" + "=" * 60)
print("KEY STATISTICS FOR NARRATIVE")
print("=" * 60)

total_revenue = df['price'].sum()
avg_price = df['price'].mean()
most_common_route = df['route'].mode()[0]
total_routes = df['route'].nunique()

# Delay analysis
delay_rate = (delayed + cancelled) / total_records * 100
avg_delay = delayed_only['delay_minutes'].mean() if len(delayed_only) > 0 else 0
most_common_delay_reason = delayed_df['reason_for_delay'].mode()[0] if len(delayed_df) > 0 else 'N/A'

# Best/worst days
best_day = dow_stats['problem_rate'].idxmin()
worst_day = dow_stats['problem_rate'].idxmax()

print(f"""
📊 DATASET OVERVIEW
   - Total transactions: {total_records:,}
   - Date range: {df['date_of_journey'].min().strftime('%b %d, %Y')} to {df['date_of_journey'].max().strftime('%b %d, %Y')}
   - Unique routes: {total_routes}

💰 REVENUE INSIGHTS
   - Total revenue: £{total_revenue:,.0f}
   - Average ticket price: £{avg_price:.2f}
   - Most popular route: {most_common_route}

🚆 RELIABILITY METRICS
   - On-time rate: {on_time/total_records*100:.1f}%
   - Delay rate: {delayed/total_records*100:.1f}%
   - Cancellation rate: {cancelled/total_records*100:.1f}%
   - Average delay duration: {avg_delay:.0f} minutes
   - Most common delay reason: {most_common_delay_reason}

📅 TEMPORAL PATTERNS
   - Best day for travel: {best_day} ({dow_stats.loc[best_day, 'problem_rate']:.1f}% problem rate)
   - Worst day for travel: {worst_day} ({dow_stats.loc[worst_day, 'problem_rate']:.1f}% problem rate)
""")

print("\n✅ Analysis complete! Check the 'output/' directory for visualizations.")
print("=" * 60)
