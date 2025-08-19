
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage

# Load the cleaned dataset
data = pd.read_csv("/home/ubuntu/Heart_Disease_Project/data/cleaned_heart_disease.csv")

X = data.drop("target", axis=1)
y = data["target"]

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-Means Clustering
# Determine optimal K using the elbow method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init="k-means++", random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss, marker="o", linestyle="--")
plt.title("Elbow Method for K-Means\n(Optimal K is where the elbow occurs)")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS (Within-Cluster Sum of Squares)")
plt.grid(True)
plt.savefig("/home/ubuntu/Heart_Disease_Project/results/kmeans_elbow_method.png")
plt.close()

# Apply K-Means with an assumed optimal K (e.g., 3, based on typical elbow observation)
# In a real scenario, you would analyze the plot to pick the best K
optimal_k = 3 
kmeans = KMeans(n_clusters=optimal_k, init="k-means++", random_state=42, n_init=10)
clusters_kmeans = kmeans.fit_predict(X_scaled)

# Add cluster labels to the original data for comparison
data["kmeans_cluster"] = clusters_kmeans

# Hierarchical Clustering
# Create linkage matrix
linked = linkage(X_scaled, method="ward")

plt.figure(figsize=(15, 8))
dendrogram(linked, orientation="top", distance_sort="descending", show_leaf_counts=True)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Sample Index")
plt.ylabel("Distance")
plt.savefig("/home/ubuntu/Heart_Disease_Project/results/hierarchical_dendrogram.png")
plt.close()

# Apply Hierarchical Clustering (e.g., 3 clusters)
optimal_h_clusters = 3
hierarchical_cluster = AgglomerativeClustering(n_clusters=optimal_h_clusters, metric="euclidean", linkage="ward")
clusters_hierarchical = hierarchical_cluster.fit_predict(X_scaled)

data["hierarchical_cluster"] = clusters_hierarchical

# Compare clusters with actual disease labels (target)
# K-Means comparison
kmeans_comparison = pd.crosstab(data["target"], data["kmeans_cluster"])
print("\nK-Means Cluster Comparison with Actual Target:\n", kmeans_comparison)
kmeans_comparison.to_csv("/home/ubuntu/Heart_Disease_Project/results/kmeans_cluster_comparison.csv")

# Hierarchical comparison
hierarchical_comparison = pd.crosstab(data["target"], data["hierarchical_cluster"])
print("\nHierarchical Cluster Comparison with Actual Target:\n", hierarchical_comparison)
hierarchical_comparison.to_csv("/home/ubuntu/Heart_Disease_Project/results/hierarchical_cluster_comparison.csv")

print("Unsupervised learning complete. Results saved in results/.")


