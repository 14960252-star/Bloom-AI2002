
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "flower_measurements.csv")
MODEL_PATH = os.path.join(BASE_DIR, "measurement_model.pkl")

FEATURES = [
    "flower_length_pixels",
    "flower_width_pixels",
    "area_pixels",
    "perimeter_pixels",
    "aspect_ratio",
    "circularity"
]

df = pd.read_csv(CSV_PATH)

df = df.dropna(subset=FEATURES + ["flower_name"])

X = df[FEATURES]
y = df["flower_name"]

if y.nunique() < 2:
    raise ValueError("The dataset must contain at least two flower classes.")

if y.value_counts().min() < 2:
    raise ValueError("Each flower class needs at least two images.")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Measurement Model Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

joblib.dump(model, MODEL_PATH)

print("\nModel saved at:", MODEL_PATH)
