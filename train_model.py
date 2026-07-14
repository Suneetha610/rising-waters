import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

# -------------------------------
# Create models folder if missing
# -------------------------------
os.makedirs("models", exist_ok=True)

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("flood.csv")

print("Dataset Loaded Successfully!\n")
print(df.head())

# -------------------------------
# Features and Target
# -------------------------------
X = df.drop("Flood", axis=1)
y = df["Flood"]

# -------------------------------
# Split Dataset
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Feature Scaling
# -------------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# Decision Tree
# -------------------------------
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_acc = accuracy_score(y_test, dt.predict(X_test))

# -------------------------------
# Random Forest
# -------------------------------
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))

# -------------------------------
# KNN
# -------------------------------
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
knn_acc = accuracy_score(y_test, knn.predict(X_test))

# -------------------------------
# XGBoost
# -------------------------------
xgb = XGBClassifier(
    eval_metric='logloss',
    random_state=42
)

xgb.fit(X_train, y_train)
xgb_acc = accuracy_score(y_test, xgb.predict(X_test))

# -------------------------------
# Print Results
# -------------------------------
print("\n========== MODEL ACCURACY ==========\n")
print(f"Decision Tree : {dt_acc*100:.2f}%")
print(f"Random Forest : {rf_acc*100:.2f}%")
print(f"KNN           : {knn_acc*100:.2f}%")
print(f"XGBoost       : {xgb_acc*100:.2f}%")

# -------------------------------
# Select Best Model
# -------------------------------
models = {
    "Decision Tree": (dt, dt_acc),
    "Random Forest": (rf, rf_acc),
    "KNN": (knn, knn_acc),
    "XGBoost": (xgb, xgb_acc)
}

best_name = max(models, key=lambda x: models[x][1])
best_model = models[best_name][0]

print("\nBest Model :", best_name)

# -------------------------------
# Save Model & Scaler
# -------------------------------
joblib.dump(best_model, "models/floods.save")
joblib.dump(scaler, "models/scaler.save")

print("\nModel saved successfully!")
print("Location : models/floods.save")
print("Scaler saved successfully!")
print("Location : models/scaler.save")