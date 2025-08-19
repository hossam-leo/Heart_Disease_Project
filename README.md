# Comprehensive Machine Learning Pipeline on Heart Disease UCI Dataset

This project implements a complete machine learning pipeline to analyze, predict, and visualize heart disease risks using the Heart Disease UCI Dataset. The pipeline covers data preprocessing, feature engineering, model training (supervised and unsupervised), hyperparameter tuning, and model export.

## Project Structure

```
Heart_Disease_Project/
│── data/
│ ├── heart_disease.zip
│ ├── processed.cleveland.data
│ ├── cleaned_heart_disease.csv
│ └── pca_transformed_heart_disease.csv
│── notebooks/
│ ├── 01_data_preprocessing.py
│ ├── 02_pca_analysis.py
│ ├── 03_feature_selection.py
│ ├── 04_supervised_learning.py
│ ├── 05_unsupervised_learning.py
│ └── 06_hyperparameter_tuning.py
│── models/
│ └── final_model.pkl
│── results/
│ ├── pca_explained_variance.png
│ ├── feature_importance_rf.png
│ ├── chi2_top20.png
│ ├── supervised_model_performance.txt
│ ├── Logistic_Regression_confusion_matrix.png
│ ├── Logistic_Regression_roc_curve.png
│ ├── Decision_Tree_confusion_matrix.png
│ ├── Decision_Tree_roc_curve.png
│ ├── Random_Forest_confusion_matrix.png
│ ├── Random_Forest_roc_curve.png
│ ├── SVM_confusion_matrix.png
│ ├── SVM_roc_curve.png
│ ├── kmeans_elbow_method.png
│ ├── hierarchical_dendrogram.png
│ ├── kmeans_cluster_comparison.csv
│ ├── hierarchical_cluster_comparison.csv
│ └── hyperparameter_tuning_results.txt
│── README.md
│── requirements.txt
│── .gitignore
```

## Setup and Installation

1.  **Clone the repository:**

    ```bash
    git clone <repository_url>
    cd Heart_Disease_Project
    ```

2.  **Create a virtual environment (recommended):**

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

## Usage

Each step of the pipeline is implemented as a separate Python script in the `notebooks/` directory. You can run them sequentially:

1.  **Data Preprocessing & Cleaning:**

    ```bash
    python notebooks/01_data_preprocessing.py
    ```

2.  **Dimensionality Reduction (PCA):**

    ```bash
    python notebooks/02_pca_analysis.py
    ```

3.  **Feature Selection:**

    ```bash
    python notebooks/03_feature_selection.py
    ```

4.  **Supervised Learning (Classification Models):**

    ```bash
    python notebooks/04_supervised_learning.py
    ```

5.  **Unsupervised Learning (Clustering):**

    ```bash
    python notebooks/05_unsupervised_learning.py
    ```

6.  **Hyperparameter Tuning:**

    ```bash
    python notebooks/06_hyperparameter_tuning.py
    ```

## Results

All generated plots, performance metrics, and intermediate data files are saved in the `results/` and `data/` directories, respectively. The final trained model is saved as `models/final_model.pkl`.

## Dataset

The Heart Disease UCI Dataset is publicly available from the UCI Machine Learning Repository. The dataset is automatically downloaded during the data preprocessing step.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details (if applicable).


