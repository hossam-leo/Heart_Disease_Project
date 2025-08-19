
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

# Load the cleaned dataset
data = pd.read_csv("/home/ubuntu/Heart_Disease_Project/data/pca_transformed_heart_disease.csv")

X = data.drop("target", axis=1)
y = data["target"]

# Split the dataset into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Define the model for tuning (SVM was the best performing)
model = SVC(probability=True, random_state=42)

# Define parameter grid for GridSearchCV
param_grid = {
    "C": [0.1, 1, 10, 100],
    "gamma": [1, 0.1, 0.01, 0.001],
    "kernel": ["rbf"]
}

# GridSearchCV
print("\nStarting GridSearchCV...")
grid_search = GridSearchCV(model, param_grid, cv=5, scoring="roc_auc", n_jobs=-1)
grid_search.fit(X_train, y_train)

print("GridSearchCV Best Parameters:", grid_search.best_params_)
print("GridSearchCV Best ROC AUC Score:", grid_search.best_score_)

# Define parameter distributions for RandomizedSearchCV
param_dist = {
    "C": [0.1, 1, 10, 100, 1000],
    "gamma": [1, 0.1, 0.01, 0.001, 0.0001],
    "kernel": ["rbf"]
}

# RandomizedSearchCV
print("\nStarting RandomizedSearchCV...")
random_search = RandomizedSearchCV(model, param_distributions=param_dist, n_iter=10, cv=5, scoring="roc_auc", random_state=42, n_jobs=-1)
random_search.fit(X_train, y_train)

print("RandomizedSearchCV Best Parameters:", random_search.best_params_)
print("RandomizedSearchCV Best ROC AUC Score:", random_search.best_score_)

# Select the best model from either search
if grid_search.best_score_ >= random_search.best_score_:
    best_model = grid_search.best_estimator_
    best_score = grid_search.best_score_
    best_params = grid_search.best_params_
    search_type = "GridSearchCV"
else:
    best_model = random_search.best_estimator_
    best_score = random_search.best_score_
    best_params = random_search.best_params_
    search_type = "RandomizedSearchCV"

print(f"\nBest Model (from {search_type}):")
print(f"  Parameters: {best_params}")
print(f"  ROC AUC Score: {best_score:.4f}")

# Evaluate the best model on the test set
y_pred_best = best_model.predict(X_test)
y_prob_best = best_model.predict_proba(X_test)[:, 1]

accuracy_best = accuracy_score(y_test, y_pred_best)
precision_best = precision_score(y_test, y_pred_best)
recall_best = recall_score(y_test, y_pred_best)
f1_best = f1_score(y_test, y_pred_best)
roc_auc_best = roc_auc_score(y_test, y_prob_best)

print(f"\nBest Model Performance on Test Set:")
print(f"  Accuracy: {accuracy_best:.4f}")
print(f"  Precision: {precision_best:.4f}")
print(f"  Recall: {recall_best:.4f}")
print(f"  F1-Score: {f1_best:.4f}")
print(f"  ROC AUC: {roc_auc_best:.4f}")

# Save the best model
joblib.dump(best_model, '/home/ubuntu/Heart_Disease_Project/models/final_model.pkl')

# Save tuning results to a file
with open("/home/ubuntu/Heart_Disease_Project/results/hyperparameter_tuning_results.txt", "w") as f:
    f.write(f"Best Model (from {search_type}):\n")
    f.write(f"  Parameters: {best_params}\n")
    f.write(f"  ROC AUC Score: {best_score:.4f}\n\n")
    f.write(f"Best Model Performance on Test Set:\n")
    f.write(f"  Accuracy: {accuracy_best:.4f}\n")
    f.write(f"  Precision: {precision_best:.4f}\n")
    f.write(f"  Recall: {recall_best:.4f}\n")
    f.write(f"  F1-Score: {f1_best:.4f}\n")
    f.write(f"  ROC AUC: {roc_auc_best:.4f}\n")

print("Hyperparameter tuning complete. Best model saved and results recorded.")


