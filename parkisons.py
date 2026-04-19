# Step 1: Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# Step 2: Load the data
df = pd.read_csv('pk_dataset.txt')
print("Shape:", df.shape)
print(df['status'].value_counts())

# Step 3: Split features and target
X = df.drop(columns=['name', 'status'])
y = df['status']

# Step 4: Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Scale the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 6: Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# Step 7: Train SVM
svm = SVC(kernel='rbf', random_state=42)
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)

# Step 8: Print results
print("\n--- Random Forest ---")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))

print("\n--- SVM ---")
print("Accuracy:", accuracy_score(y_test, svm_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, svm_pred))

# Step 9: Labels for confusion matrix boxes
labels = [['True Negative', 'False Positive'], ['False Negative', 'True Positive']]

# Step 10: Random Forest Confusion Matrix
cm_rf = confusion_matrix(y_test, rf_pred)

fig, ax = plt.subplots(figsize=(6,5))
im = ax.imshow(cm_rf, cmap='Blues')
plt.colorbar(im)
ax.set_title('Random Forest - Confusion Matrix', fontsize=13, pad=15)
ax.set_xlabel('Predicted', fontsize=11)
ax.set_ylabel('Actual', fontsize=11)
ax.set_xticks([0,1])
ax.set_yticks([0,1])
ax.set_xticklabels(['Healthy', "Parkinson's"])
ax.set_yticklabels(['Healthy', "Parkinson's"])

total = cm_rf.sum()
for i in range(2):
    for j in range(2):
        count = cm_rf[i,j]
        percent = round((count / total) * 100, 1)
        ax.text(j, i-0.15, labels[i][j], ha='center', va='center', fontsize=8, color='gray')
        ax.text(j, i+0.1, str(count), ha='center', va='center', fontsize=15, fontweight='bold', color='black')
        ax.text(j, i+0.3, f'({percent}%)', ha='center', va='center', fontsize=9, color='dimgray')

plt.tight_layout()
plt.savefig('rf_confusion_matrix.png')
plt.show(block=True)

# Step 11: SVM Confusion Matrix
cm_svm = confusion_matrix(y_test, svm_pred)

fig, ax = plt.subplots(figsize=(6,5))
im = ax.imshow(cm_svm, cmap='Reds')
plt.colorbar(im)
ax.set_title('SVM - Confusion Matrix', fontsize=13, pad=15)
ax.set_xlabel('Predicted', fontsize=11)
ax.set_ylabel('Actual', fontsize=11)
ax.set_xticks([0,1])
ax.set_yticks([0,1])
ax.set_xticklabels(['Healthy', "Parkinson's"])
ax.set_yticklabels(['Healthy', "Parkinson's"])

total = cm_svm.sum()
for i in range(2):
    for j in range(2):
        count = cm_svm[i,j]
        percent = round((count / total) * 100, 1)
        ax.text(j, i-0.15, labels[i][j], ha='center', va='center', fontsize=8, color='gray')
        ax.text(j, i+0.1, str(count), ha='center', va='center', fontsize=15, fontweight='bold', color='black')
        ax.text(j, i+0.3, f'({percent}%)', ha='center', va='center', fontsize=9, color='dimgray')

plt.tight_layout()
plt.savefig('svm_confusion_matrix.png')
plt.show(block=True)