import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import kaggle
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, StratifiedKFold, LeaveOneOut, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# 1. Load and explore dataset
# ---------------------------
try:
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files("uciml/iris", path=".", unzip=True)
except Exception as e:
    print(f"Kaggle download skipped (File likely exists): {e}")

df = pd.read_csv("Iris.csv")
X = df.drop(columns=['Id', 'Species'])
y = df['Species']

# 2. FEATURE SCALING (Standardization)
# College Concept: Distance-based models need features on the same scale.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# 3. HYPERPARAMETER TUNING (Grid Search)
# College Concept: Automatically finding the best 'K' for KNN using Cross-Validation.
print("--- Tuning KNN ---")
knn_params = {'n_neighbors': np.arange(1, 31), 'weights': ['uniform', 'distance']}
knn_grid = GridSearchCV(KNeighborsClassifier(), knn_params, cv=5)
knn_grid.fit(X_train, y_train)

best_model = knn_grid.best_estimator_
print(f"Best KNN Params: {knn_grid.best_params_}")
print(f"Best KNN Train Score: {knn_grid.best_score_:.4f}")

# 4. DIMENSIONALITY REDUCTION (PCA)
# College Concept: Compressing 4D features into 2D for visualization.
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 7))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette='viridis', s=70)
plt.title('Iris Dataset: 4D Features Compressed to 2D via PCA')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title='Species')
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('supervised_pca_visualization.png')
plt.show()

# 5. CROSS-VALIDATION COMPARISON
# College Concept: Comparing reliability of different CV techniques.
print("\n--- Comparing Cross-Validation Techniques ---")
cv_strategies = {
    "K-Fold (5-fold)": KFold(n_splits=5, shuffle=True, random_state=42),
    "Stratified K-Fold (5-fold)": StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    "LOOCV (Leave-One-Out)": LeaveOneOut()
}

for name, cv_strategy in cv_strategies.items():
    scores = cross_val_score(best_model, X_scaled, y, cv=cv_strategy)
    print(f"{name}:")
    print(f"  - Mean Accuracy: {scores.mean():.4f}")
    print(f"  - Std Deviation: {scores.std():.4f}")

# 6. FINAL EVALUATION
y_pred = best_model.predict(X_test)
print("\n--- Final Model Report (Best Tuned KNN) ---")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred))

# 7. SAVE CONFUSION MATRIX
# College Concept: Visualizing exactly where the model is 'confused'.
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Setosa', 'Versicolor', 'Virginica'],
            yticklabels=['Setosa', 'Versicolor', 'Virginica'])
plt.title('Final Model: Confusion Matrix (Best Tuned KNN)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
plt.show()

print("\nVisualizations saved as 'supervised_pca_visualization.png' and 'confusion_matrix.png'")
