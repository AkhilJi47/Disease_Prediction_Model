
import pandas as pd
from joblib import load
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load datasets
train_df = pd.read_csv("./dataset/training_data.csv")
test_df = pd.read_csv("./dataset/test_data.csv")

# Remove unnecessary empty columns
train_df = train_df.loc[
    :, ~train_df.columns.str.contains("^Unnamed")
]
test_df = test_df.loc[
    :, ~test_df.columns.str.contains("^Unnamed")
]

# Separate features and target
X_train = train_df.drop(columns=["prognosis"])
X_test = test_df.drop(columns=["prognosis"])
y_test = test_df["prognosis"]

# Match test features with training features
X_test = X_test.reindex(columns=X_train.columns)

# Load trained Random Forest model
model = load("./saved_model/random_forest.joblib")

# Predict on testing data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred) * 100

print("\n========== MODEL EVALUATION ==========")

print(f"\nRandom Forest Accuracy: {accuracy:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\n======================================")
