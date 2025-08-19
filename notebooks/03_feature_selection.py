import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler

# Load cleaned data
DATA_PATH = '/home/ubuntu/Heart_Disease_Project/data/cleaned_heart_disease.csv'
RESULTS_DIR = '/home/ubuntu/Heart_Disease_Project/results'

data = pd.read_csv(DATA_PATH)
X = data.drop('target', axis=1)
y = data['target']

# 1) RandomForest feature importance
rf = RandomForestClassifier(n_estimators=500, random_state=42)
rf.fit(X, y)
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(12, 8))
sns.barplot(x=importances.values[:20], y=importances.index[:20], orient='h', color='#1f77b4')
plt.title('Top 20 Feature Importances (RandomForest)')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/feature_importance_rf.png', dpi=200)
plt.close()

importances.to_csv(f'{RESULTS_DIR}/feature_importance_rf.csv')

# 2) RFE with Logistic Regression
logreg = LogisticRegression(max_iter=2000, solver='liblinear')
# select top k features (~10 or up to number of features)
k = min(10, X.shape[1])
rfe = RFE(logreg, n_features_to_select=k)
rfe.fit(X, y)

selected_features_rfe = X.columns[rfe.support_].tolist()
with open(f'{RESULTS_DIR}/selected_features_rfe.txt', 'w') as f:
    f.write('\n'.join(selected_features_rfe))

# 3) Chi-Square Test (requires non-negative features)
X_minmax = MinMaxScaler().fit_transform(X)
chi2_scores, pvals = chi2(X_minmax, y)
chi2_df = pd.DataFrame({'feature': X.columns, 'chi2': chi2_scores, 'pvalue': pvals})
chi2_df.sort_values(by='chi2', ascending=False, inplace=True)
chi2_df.to_csv(f'{RESULTS_DIR}/chi2_feature_scores.csv', index=False)

plt.figure(figsize=(12, 8))
sns.barplot(data=chi2_df.head(20), x='chi2', y='feature', orient='h', color='#ff7f0e')
plt.title('Top 20 Features by Chi-Square Score')
plt.xlabel('Chi2 Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/chi2_top20.png', dpi=200)
plt.close()

# Save a consolidated list: intersection and union of top features
top_rf = importances.head(k).index.tolist()
intersection = sorted(list(set(selected_features_rfe).intersection(top_rf)))
union = sorted(list(set(selected_features_rfe).union(top_rf)))

pd.Series(intersection).to_csv(f'{RESULTS_DIR}/features_intersection_rf_rfe.csv', index=False, header=['feature'])
pd.Series(union).to_csv(f'{RESULTS_DIR}/features_union_rf_rfe.csv', index=False, header=['feature'])

print('Feature selection complete. Outputs saved in results/.')


