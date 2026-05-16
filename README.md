# 🌸 Iris Species Classification: Advanced ML Pipeline

This repository contains an end-to-end supervised machine learning pipeline for the classic **Iris Dataset**. While the dataset is a "hello world" of ML, this project implements industry-standard practices to ensure model reliability and interpretability.

---

## 📊 About the Data
The Iris dataset consists of **150 samples** of three different species of Iris flowers:
1.  **Iris-Setosa**
2.  **Iris-Versicolor**
3.  **Iris-Virginica**

Each sample has four features measured in centimeters: **Sepal Length, Sepal Width, Petal Length, and Petal Width**.

---

## 🚀 The Pipeline (A to Z)

### 1. Exploratory Data Analysis (EDA)
Before modeling, we analyze the distribution and correlation of features. We observed that while *Setosa* is linearly separable, *Versicolor* and *Virginica* have significant overlap, requiring a more robust classifier.

### 2. Feature Scaling (Standardization)
**Why?** Algorithms like KNN and SVM calculate distances between points. Without scaling, a feature with a large range (e.g., 0-100) would unfairly dominate a feature with a small range (e.g., 0-1). We use `StandardScaler` to give all features a mean of 0 and variance of 1.

### 3. Dimensionality Reduction (PCA)
**Why?** Humans cannot visualize the 4-dimensional feature space. We use **Principal Component Analysis (PCA)** to project the 4D data into 2D. This allows us to visually inspect how well the classes are separated before training the model.

### 4. Hyperparameter Tuning (Grid Search)
**Why?** Instead of arbitrarily picking the number of neighbors ($K$) for KNN, we use `GridSearchCV`. 
- **Search Space:** $K=1$ to $K=30$ and weight types (`uniform` vs `distance`).
- **Optimization:** We use 5-fold cross-validation to find the mathematically optimal settings.

### 5. Robust Evaluation (Stratified K-Fold)
**Why?** To ensure our accuracy isn't a "fluke," we compare multiple cross-validation techniques:
- **Stratified K-Fold:** Ensures each fold has an equal proportion of all 3 species. This is the most reliable method for classification.
- **LOOCV:** Used to measure the stability of the model (though it revealed higher variance).

---

## 📈 Results

| Metric | Value |
| :--- | :--- |
| **Best K (Neighbors)** | 1 |
| **Test Accuracy** | ~98% |
| **Model Stability (Std Dev)** | ~0.05 |

### Visualizations
<table>
  <tr>
    <td><b>PCA Visualization (4D to 2D)</b></td>
    <td><b>Confusion Matrix</b></td>
  </tr>
  <tr>
    <td><img src="supervised_pca_visualization.png" width="400"></td>
    <td><img src="confusion_matrix.png" width="400"></td>
  </tr>
</table>

---

## 🛠️ Tech Stack
- **Language:** Python 3.12
- **Libraries:** Scikit-learn, Pandas, NumPy, Seaborn, Matplotlib

---

## 💻 How to Run
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the analysis: `python iris.py`
