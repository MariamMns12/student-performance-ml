import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# ----------------------------------------
# Load dataset
# ----------------------------------------
df = pd.read_csv("student-por.csv", sep=';')

print("RUNNING FILE:", __file__)
print("COLUMNS:", df.columns)

# ----------------------------------------
# Create target column (performance)
# ----------------------------------------
def categorize(g):
    if g >= 15:
        return "High"
    elif g >= 10:
        return "Medium"
    else:
        return "Low"

df["performance"] = df["G3"].apply(categorize)

print("HAS performance BEFORE encoding?", "performance" in df.columns)

# ----------------------------------------
# Drop G3 (we already extracted final grade)
# ----------------------------------------
df = df.drop(columns=["G3"])

# ----------------------------------------
# Split BEFORE one-hot encoding
# ----------------------------------------
y = df["performance"]
X = df.drop("performance", axis=1)

# ----------------------------------------
# One-hot encode ONLY the feature set
# ----------------------------------------
X = pd.get_dummies(X, drop_first=True)

print("HAS performance AFTER encoding?", "performance" in X.columns)

# ----------------------------------------
# Scale numerical data
# ----------------------------------------
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ----------------------------------------
# Models
# ----------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=300),
    "SVM": SVC(),
    "Random Forest": RandomForestClassifier(n_estimators=200)
}

print("\n=== MODEL PERFORMANCE ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"{name}: "
          f"Accuracy={accuracy_score(y_test, pred):.3f}, "
          f"Precision={precision_score(y_test, pred, average='macro'):.3f}, "
          f"Recall={recall_score(y_test, pred, average='macro'):.3f}, "
          f"F1={f1_score(y_test, pred, average='macro'):.3f}")
