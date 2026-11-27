#!/usr/bin/env python3
"""Visualize Ann Arbor neighborhood clusters on a map."""

import pandas as pd
import matplotlib.pyplot as plt
import json
import numpy as np

# Load data
df = pd.read_csv('data/ann_arbor/rentals_with_stats.csv')
with open('models/ann_arbor/rental_price_model_metadata.json') as f:
    metadata = json.load(f)

centroids = metadata['cluster_centroids']

# Create figure
fig, ax = plt.subplots(figsize=(14, 10))

# Color palette for clusters
colors = plt.cm.tab10(np.linspace(0, 1, 10))

# Plot each cluster's points
for cluster_id, centroid_info in centroids.items():
    cluster_df = df[df['Cluster_ID'] == int(cluster_id)]
    color = colors[int(cluster_id)]

    # Plot individual listings
    ax.scatter(
        cluster_df['Longitude'],
        cluster_df['Latitude'],
        c=[color],
        alpha=0.5,
        s=30,
        label=f"{centroid_info['name']} ({centroid_info['count']})"
    )

    # Plot centroid as larger marker
    ax.scatter(
        centroid_info['longitude'],
        centroid_info['latitude'],
        c=[color],
        s=200,
        marker='*',
        edgecolors='black',
        linewidths=1.5
    )

    # Add neighborhood label
    ax.annotate(
        centroid_info['name'],
        (centroid_info['longitude'], centroid_info['latitude']),
        xytext=(5, 5),
        textcoords='offset points',
        fontsize=9,
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7)
    )

# Styling
ax.set_xlabel('Longitude', fontsize=12)
ax.set_ylabel('Latitude', fontsize=12)
ax.set_title('Ann Arbor Rental Neighborhoods (K-Means Clusters)\n938 listings across 10 neighborhoods', fontsize=14)
ax.legend(loc='upper left', fontsize=9, title='Neighborhood (count)')
ax.grid(True, alpha=0.3)

# Set aspect ratio to approximate real-world proportions
ax.set_aspect('equal')

plt.tight_layout()
plt.savefig('ann_arbor_clusters.png', dpi=150, bbox_inches='tight')
print("Saved visualization to ann_arbor_clusters.png")
plt.show()
