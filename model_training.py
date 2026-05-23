import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier

print("===== Loading Dataset =====")

# Load dataset
df = pd.read_csv("autism_data.csv")

# Remove unnecessary column if present
if "result" in df.columns:
    df.drop("result", axis=1, inplace=True)

print("Dataset Shape:", df.shape)

# Fill missing values
df = df.fillna("Unknown")

print("\n===== Encoding Categorical Data =====")

# Convert categorical columns into numeric values
df = pd.get_dummies(df, dtype=int)

# Target column
target_column = "Class/ASD_YES"

# Features and target
X = df.drop(target_column, axis=1)
y = df[target_column]

print("Total Features:", X.shape[1])

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# Random Forest Model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    random_state=42
)

print("\n===== Training Random Forest Model =====")

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Cross-validation
cv_scores = cross_val_score(model, X, y, cv=5)
cv_mean = cv_scores.mean()

# Display results
print("\n===== Model Evaluation =====")
print(f"Accuracy      : {accuracy:.4f}")
print(f"Precision     : {precision:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"F1-Score      : {f1:.4f}")
print(f"CV Mean Score : {cv_mean:.4f}")

# Save model
joblib.dump(model, "model.pkl")

# Save feature columns
joblib.dump(X.columns.tolist(), "feature_columns.pkl")

print("\n===== Model Saved Successfully =====")
print("Saved model.pkl")
print("Saved feature_columns.pkl")

print("\nProject training completed successfully!")