import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, classification_report, confusion_matrix

# 🔹 Load dataset
df = pd.read_csv("Application_Data.csv")

# 🔹 Drop unnecessary column
df = df.drop("Applicant_ID", axis=1)

# 🔹 Convert categorical columns to numeric
df = pd.get_dummies(df)

# 🔹 Split features and target
X = df.drop("Status", axis=1)
y = df["Status"]

# 🔹 Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🔹 Create Decision Tree model
model = DecisionTreeClassifier(max_depth=5)

# 🔹 Train model
model.fit(X_train, y_train)

print("Model Training Completed!\n")

# 🔹 Predictions
y_pred = model.predict(X_test)

# 🔹 Evaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
print("Model Precision:", precision)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# 🔹 Confusion Matrix (optional)
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# 🔹 Count Plot (like your graph)
plt.figure(figsize=(6,4))
sns.countplot(x=y)
plt.title("Credit Card Approval Count")
plt.xlabel("Status (0 = Not Approved, 1 = Approved)")
plt.ylabel("Count")
plt.show()