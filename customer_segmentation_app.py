# =========================================
# CUSTOMER SEGMENTATION WITH MEANINGFUL LABELS
# =========================================

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================
# STEP 1 — GET CSV FILE
# =========================================
file_path = input("Enter path of the CSV file: ")
df = pd.read_csv(file_path)

print("\nDataset Loaded Successfully!")
print(df.head())

# =========================================
# STEP 2 — SELECT FEATURES
# =========================================
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# =========================================
# STEP 3 — SCALE DATA
# =========================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================================
# STEP 4 — K-MEANS CLUSTERING
# =========================================
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# =========================================
# STEP 5 — ANALYZE CLUSTERS
# =========================================
cluster_summary = df.groupby('Cluster')[[
    'Annual Income (k$)',
    'Spending Score (1-100)'
]].mean()

print("\nCluster Summary:")
print(cluster_summary)

# =========================================
# STEP 6 — ASSIGN MEANINGFUL NAMES
# =========================================
cluster_names = {}

for cluster, row in cluster_summary.iterrows():
    income = row['Annual Income (k$)']
    spending = row['Spending Score (1-100)']

    if income > 60 and spending > 60:
        cluster_names[cluster] = "Premium Customers"
    elif income > 60 and spending <= 40:
        cluster_names[cluster] = "Careful Customers"
    elif income <= 40 and spending > 60:
        cluster_names[cluster] = "Impulsive Buyers"
    elif income <= 40 and spending <= 40:
        cluster_names[cluster] = "Budget Customers"
    else:
        cluster_names[cluster] = "Average Customers"

# Add names to dataset
df['Customer Segment'] = df['Cluster'].map(cluster_names)

# =========================================
# STEP 7 — SAVE OUTPUT
# =========================================
output_file = "segmented_customers_named.csv"
df.to_csv(output_file, index=False)

print("\nSegmentation Completed!")
print(f"Output saved as: {output_file}")

# =========================================
# STEP 8 — VISUALIZE WITH NAMES
# =========================================
plt.figure(figsize=(9,7))

sns.scatterplot(
    x=df['Annual Income (k$)'],
    y=df['Spending Score (1-100)'],
    hue=df['Customer Segment'],
    palette='Set1',
    s=100
)

plt.title("Customer Segmentation with Meaningful Labels")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="Customer Groups")

plt.show()
