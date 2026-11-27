#!/usr/bin/env python3
"""Visualize Ann Arbor neighborhood clusters on a static map with basemap tiles."""

import pandas as pd
import matplotlib.pyplot as plt
import json
import numpy as np
import contextily as cx

# Load data
df = pd.read_csv('data/ann_arbor/rentals_with_stats.csv')
with open('models/ann_arbor/rental_price_model_metadata.json') as f:
    metadata = json.load(f)

centroids = metadata['cluster_centroids']

# Create figure
fig, ax = plt.subplots(figsize=(14, 12))

# Color palette for clusters
colors = {
    0: '#1f77b4',  # blue
    1: '#ff7f0e',  # orange
    2: '#2ca02c',  # green
    3: '#d62728',  # red
    4: '#9467bd',  # purple
    5: '#8c564b',  # brown
    6: '#e377c2',  # pink
    7: '#7f7f7f',  # gray
    8: '#bcbd22',  # olive
    9: '#17becf',  # cyan
}

# Convert lat/lon to Web Mercator (EPSG:3857) for contextily
def to_web_mercator(lon, lat):
    """Convert WGS84 to Web Mercator."""
    lon = np.asarray(lon)
    lat = np.asarray(lat)
    x = lon * 20037508.34 / 180
    y = np.log(np.tan((90 + lat) * np.pi / 360)) / (np.pi / 180)
    y = y * 20037508.34 / 180
    return x, y

# Plot each cluster's points
for cluster_id, centroid_info in centroids.items():
    cluster_df = df[df['Cluster_ID'] == int(cluster_id)]
    color = colors[int(cluster_id)]

    # Convert coordinates
    xs, ys = to_web_mercator(cluster_df['Longitude'].values, cluster_df['Latitude'].values)

    # Plot individual listings
    ax.scatter(
        xs, ys,
        c=color,
        alpha=0.6,
        s=40,
        edgecolors='white',
        linewidths=0.5,
        label=f"{centroid_info['name']} ({centroid_info['count']})",
        zorder=3
    )

    # Plot centroid as larger marker
    cx_c, cy_c = to_web_mercator(centroid_info['longitude'], centroid_info['latitude'])
    ax.scatter(
        cx_c, cy_c,
        c=color,
        s=300,
        marker='*',
        edgecolors='black',
        linewidths=2,
        zorder=4
    )

# Add basemap first
cx.add_basemap(ax, source=cx.providers.CartoDB.Positron, zoom=13)

# Now add labels after basemap so we know the coordinate scale
# Get axis limits to calculate proper offsets
xlim = ax.get_xlim()
ylim = ax.get_ylim()
x_range = xlim[1] - xlim[0]
y_range = ylim[1] - ylim[0]

# Add labels with proper offsets in data coordinates
for cluster_id, centroid_info in centroids.items():
    color = colors[int(cluster_id)]
    cx_c, cy_c = to_web_mercator(centroid_info['longitude'], centroid_info['latitude'])

    # Offset as percentage of axis range
    offset_x = x_range * 0.02
    offset_y = y_range * 0.02

    ax.annotate(
        centroid_info['name'],
        (cx_c, cy_c),
        xytext=(cx_c + offset_x, cy_c + offset_y),
        fontsize=9,
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85, edgecolor=color, linewidth=1.5),
        arrowprops=dict(arrowstyle='->', color=color, lw=1.5),
        zorder=5
    )

# Style
ax.set_title('Ann Arbor Rental Neighborhoods\n938 listings across 10 K-Means clusters', fontsize=16, fontweight='bold', pad=15)
ax.legend(
    loc='lower left',
    fontsize=9,
    title='Neighborhood (listings)',
    title_fontsize=10,
    framealpha=0.9
)
ax.set_axis_off()

plt.tight_layout()
plt.savefig('ann_arbor_clusters_map.png', dpi=150, bbox_inches='tight', facecolor='white')
print("Saved static map to ann_arbor_clusters_map.png")
