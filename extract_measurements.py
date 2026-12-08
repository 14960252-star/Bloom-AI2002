
import os
import csv
import cv2
import numpy as np

# Project folders
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CSV_PATH = os.path.join(BASE_DIR, "flower_measurements.csv")

FLOWER_NAMES = [
    "setosa",
    "versicolor",
    "virginica",
    "rose",
    "sunflower",
    "tulip"
]

def extract_features(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return None

    image = cv2.resize(image, (300, 300))

    # Convert image to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Detect foreground using saturation and brightness
    mask = cv2.inRange(
        hsv,
        np.array([0, 35, 35]),
        np.array([179, 255, 255])
    )

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(contour)

    if area < 100:
        return None

    x, y, width, height = cv2.boundingRect(contour)

    # Shape measurements in pixels
    flower_length = float(height)
    flower_width = float(width)

    # Shape ratio
    aspect_ratio = flower_length / max(flower_width, 1)

    # Contour perimeter
    perimeter = cv2.arcLength(contour, True)

    # Approximate contour complexity
    circularity = (4 * np.pi * area) / max(perimeter ** 2, 1)

    return [
        flower_length,
        flower_width,
        area,
        perimeter,
        aspect_ratio,
        circularity
    ]


rows = []

for flower in FLOWER_NAMES:
    folder = os.path.join(DATASET_DIR, flower)

    if not os.path.isdir(folder):
        print("Folder not found:", flower)
        continue

    for filename in os.listdir(folder):
        if filename.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        ):
            image_path = os.path.join(folder, filename)

            features = extract_features(image_path)

            if features is not None:
                rows.append([flower] + features)
                print("Processed:", flower, filename)
            else:
                print("Could not extract:", filename)


with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "flower_name",
        "flower_length_pixels",
        "flower_width_pixels",
        "area_pixels",
        "perimeter_pixels",
        "aspect_ratio",
        "circularity"
    ])

    writer.writerows(rows)

print("\nExtraction completed!")
print("Total images processed:", len(rows))
print("CSV saved at:", CSV_PATH)
