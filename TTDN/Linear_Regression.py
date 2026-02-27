import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc

df = pd.read_csv(r"F:\TTDN\data\raw\cardio_train.csv", sep=",")
print(df.head())
print(df.columns)
df["age_years"] = (df["age"] / 365).astype(int)
X = df[[
    "age_years",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active"
]]

y = df["cardio"]     # Nhãn 0 / 1
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_pred_continuous = model.predict(X_test_scaled)

print("Một vài giá trị dự đoán:")
print(y_pred_continuous[:10])

threshold = 0.5
y_pred_binary = (y_pred_continuous >= threshold).astype(int)

print("Accuracy:", accuracy_score(y_test, y_pred_binary))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_binary))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_binary))

#ma tran nham lan
cm = confusion_matrix(y_test, y_pred_binary)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j])

plt.show()
#Ve histogram so sanh gtri du doan va thuc te
plt.figure()
plt.scatter(y_test, y_pred_continuous)
plt.title("True vs Predicted Values")
plt.xlabel("True Label")
plt.ylabel("Predicted Value")
plt.show()
#ROC
from sklearn.metrics import roc_curve, auc

fpr, tpr, _ = roc_curve(y_test, y_pred_continuous)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()