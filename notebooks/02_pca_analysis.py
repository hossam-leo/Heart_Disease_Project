
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np

# Load the cleaned dataset
data = pd.read_csv("/home/ubuntu/Heart_Disease_Project/data/cleaned_heart_disease.csv")

X = data.drop("target", axis=1)
y = data["target"]

# Standardize the data before applying PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA()
pca.fit(X_scaled)

# Determine optimal number of components
cum_var_exp = np.cumsum(pca.explained_variance_ratio_)

# Plot explained variance ratio
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(cum_var_exp) + 1), cum_var_exp, marker='o', linestyle='--')
plt.title('Explained Variance by Principal Components')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.grid(True)
plt.savefig('/home/ubuntu/Heart_Disease_Project/results/pca_explained_variance.png')
plt.close()

# Choose number of components that explain 95% variance
num_components = np.where(cum_var_exp >= 0.95)[0][0] + 1
print(f"Number of components to explain 95% variance: {num_components}")

pca = PCA(n_components=num_components)
X_pca = pca.fit_transform(X_scaled)

# Save PCA transformed data
X_pca_df = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(num_components)])
processed_data_pca = pd.concat([X_pca_df, y.reset_index(drop=True)], axis=1)
processed_data_pca.to_csv('/home/ubuntu/Heart_Disease_Project/data/pca_transformed_heart_disease.csv', index=False)

print('PCA analysis complete. PCA transformed data saved to pca_transformed_heart_disease.csv')


