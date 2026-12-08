
import os
import cv2
import numpy as np
import joblib

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "image_feature_model.pkl")

FLOWER_NAMES = [
    "setosa",
    "versicolor",
    "virginica",
    "rose",
    "sunflower",
    "tulip"
]


def extract_image_features(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return None

    image = cv2.resize(image, (128, 128))

    # Convert image to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    features = []

    # Extract color histograms
    for channel, bins, limits in [
        (0, 16, [0, 180]),
        (1, 16, [0, 256]),
        (2, 16, [0, 256])
    ]:
        hist = cv2.calcHist(
            [hsv], [channel], None,
            [bins], limits
        )
        hist = cv2.normalize(hist, hist).flatten()
        features.extend(hist)

    # Extract average color and color variation
    for channel in range(3):
        values = image[:, :, channel]
        features.append(float(np.mean(values)))
        features.append(float(np.std(values)))

    # Extract texture features
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features.append(float(np.mean(gray)))
    features.append(float(np.std(gray)))

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    features.append(float(laplacian.var()))

    edges = cv2.Canny(gray, 100, 200)
    features.append(float(np.mean(edges > 0)))

    return np.array(features, dtype=np.float32)


def train_model():
    X = []
    y = []

    for flower in FLOWER_NAMES:
        folder = os.path.join(DATASET_DIR, flower)

        if not os.path.isdir(folder):
            print("Missing folder:", flower)
            continue

        for filename in os.listdir(folder):
            if filename.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            ):
                path = os.path.join(folder, filename)

                features = extract_image_features(path)

                if features is not None:
                    X.append(features)
                    y.append(flower)
                    print("Loaded:", flower, filename)

    X = np.array(X)
    y = np.array(y)

    print("\nTotal images:", len(X))
    print("Flower classes:", np.unique(y))

    if len(X) == 0:
        print("No images found!")
        return

    counts = {
        flower: int(np.sum(y == flower))
        for flower in np.unique(y)
    }

    print("Images per class:", counts)

    if len(np.unique(y)) < 2 or min(counts.values()) < 2:
        print("Not enough images for training.")
        return

    # Evaluate using stratified cross-validation
    model = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42
        )
    )

    folds = min(5, min(counts.values()))
    cv = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        model, X, y,
        cv=cv,
        scoring="accuracy"
    )

    print("\nCross-validation accuracy:",
          round(scores.mean() * 100, 2), "%")
    print("Fold scores:", scores)

    # Train final model using all available images
    model.fit(X, y)

    joblib.dump(
        {
            "model": model,
            "flower_names": FLOWER_NAMES
        },
        MODEL_PATH
    )

    print("\nFeature model trained successfully!")
    print("Model saved at:", MODEL_PATH)


if __name__ == "__main__":
    train_model()


    def predict_flower(image_path):
        saved_data = joblib.load(MODEL_PATH)
        model = saved_data["model"]

        features = extract_image_features(image_path)

        if features is None:
            print("Could not read image!")
            return

        prediction = model.predict([features])[0]

        print("\nFlower Prediction:", prediction)


    if __name__ == "__main__":
        train_model()

        test_image = os.path.join(
            DATASET_DIR, "rose", "rose4.jpeg"
        )

        if os.path.exists(test_image):
            predict_flower(test_image)

