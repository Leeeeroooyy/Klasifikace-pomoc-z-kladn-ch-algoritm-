import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

data = pd.read_csv("weatherAUS.csv")

features = ["MinTemp", "MaxTemp", "Rainfall", "Humidity9am", "Humidity3pm",
            "Pressure9am", "Pressure3pm", "Temp9am", "Temp3pm"]
target = "RainTomorrow"

data = data[features + [target]].dropna()

data[target] = data[target].map({"Yes": 1, "No": 0})

X = data[features]
y = data[target]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

gnb = GaussianNB()
y_pred_gnb = cross_val_predict(gnb, X_scaled, y, cv=cv)
cm_gnb = confusion_matrix(y, y_pred_gnb)
acc_gnb = accuracy_score(y, y_pred_gnb)

knn = KNeighborsClassifier(n_neighbors=5)
y_pred_knn = cross_val_predict(knn, X_scaled, y, cv=cv)
cm_knn = confusion_matrix(y, y_pred_knn)
acc_knn = accuracy_score(y, y_pred_knn)

print("===== Gaussian Naive Bayes =====")
print("Confusion Matrix:\n", cm_gnb)
print("Accuracy:", round(acc_gnb * 100, 2), "%")

print("\n===== k-Nearest Neighbours =====")
print("Confusion Matrix:\n", cm_knn)
print("Accuracy:", round(acc_knn * 100, 2), "%")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(cm_gnb, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title(f"Gaussian Naive Bayes\nAccuracy: {acc_gnb*100:.2f}%")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
axes[0].set_xticklabels(["No", "Yes"])
axes[0].set_yticklabels(["No", "Yes"])

sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Greens', ax=axes[1])
axes[1].set_title(f"k-Nearest Neighbours (k=5)\nAccuracy: {acc_knn*100:.2f}%")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
axes[1].set_xticklabels(["No", "Yes"])
axes[1].set_yticklabels(["No", "Yes"])

plt.tight_layout()
plt.show()
