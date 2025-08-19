
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Define column names based on heart-disease.names file
column_names = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal', 'target'
]

# Load the dataset
data = pd.read_csv('/home/ubuntu/Heart_Disease_Project/data/processed.cleveland.data', names=column_names, na_values='?')

# Handle missing values by dropping rows with NaNs for simplicity
data.dropna(inplace=True)

# Convert 'ca' and 'thal' to numeric, as they might be loaded as objects due to '?'
data['ca'] = pd.to_numeric(data['ca'])
data['thal'] = pd.to_numeric(data['thal'])

# Separate features (X) and target (y)
X = data.drop('target', axis=1)
y = data['target']

# Convert target to binary (0 for no disease, 1 for disease)
y = y.apply(lambda x: 1 if x > 0 else 0)

# Identify categorical and numerical features
categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

# One-hot encode categorical features
X = pd.get_dummies(X, columns=categorical_features, drop_first=True)

# Standardize numerical features using StandardScaler
scaler = StandardScaler()
X[numerical_features] = scaler.fit_transform(X[numerical_features])

# Save the processed data
processed_data = pd.concat([X, y], axis=1)
processed_data.to_csv('/home/ubuntu/Heart_Disease_Project/data/cleaned_heart_disease.csv', index=False)

print('Data preprocessing and cleaning complete. Cleaned data saved to cleaned_heart_disease.csv')


