
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# =====================================
# 1. Settings
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "flower_shop_web/flower_model.keras")

IMAGE_SIZE = (180, 180)
BATCH_SIZE = 4
SEED = 42

classes = [
    "setosa",
    "versicolor",
    "virginica",
    "rose",
    "sunflower",
    "tulip"
]

tf.keras.utils.set_random_seed(SEED)

# =====================================
# 2. Load Original Images
# =====================================

images = []
labels = []

for class_index, flower in enumerate(classes):

    folder = os.path.join(DATASET_DIR, flower)

    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Missing folder: {flower}")

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        )
    ]

    if len(files) < 5:
        raise ValueError(f"Not enough images in {flower}")

    for file in files:

        path = os.path.join(folder, file)

        try:
            image = tf.keras.utils.load_img(
                path,
                target_size=IMAGE_SIZE
            )

            image = tf.keras.utils.img_to_array(image)

            images.append(image)
            labels.append(class_index)

        except Exception as error:
            print("Skipped:", path, error)

    print(f"{flower}: {len(files)} images")

X = np.array(images, dtype=np.float32)
y = np.array(labels)

print("\nTotal images:", len(X))

# =====================================
# 3. Data Augmentation
# =====================================

augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10)
])

# =====================================
# 4. Build Model
# =====================================

def build_model():

    base_model = MobileNetV2(
        input_shape=(180, 180, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = layers.Input(shape=(180, 180, 3))

    x = augmentation(inputs)
    x = preprocess_input(x)

    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(
        len(classes),
        activation="softmax"
    )(x)

    model = models.Model(inputs, outputs)

    return model, base_model

# =====================================
# 5. Cross Validation
# =====================================

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

fold_accuracies = []

print("\nStarting 5-Fold Cross Validation...\n")

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):

    print(f"\n========== Fold {fold} ==========")

    X_train = X[train_idx]
    y_train = tf.keras.utils.to_categorical(
        y[train_idx],
        num_classes=len(classes)
    )

    X_val = X[val_idx]
    y_val = tf.keras.utils.to_categorical(
        y[val_idx],
        num_classes=len(classes)
    )

    model, base_model = build_model()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        )
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    loss, accuracy = model.evaluate(
        X_val,
        y_val,
        verbose=0
    )

    fold_accuracies.append(accuracy)

    print(f"Fold {fold} Accuracy: {accuracy * 100:.2f}%")

    del model
    del base_model

# =====================================
# 6. Cross Validation Results
# =====================================

mean_accuracy = np.mean(fold_accuracies)
std_accuracy = np.std(fold_accuracies)

print("\n========== Final Results ==========")
print(f"Average Accuracy: {mean_accuracy * 100:.2f}%")
print(f"Standard Deviation: {std_accuracy * 100:.2f}%")

# =====================================
# 7. Train Final Model
# =====================================

print("\nTraining final model using all images...")

final_model, final_base = build_model()

final_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

all_labels = tf.keras.utils.to_categorical(
    y,
    num_classes=len(classes)
)

final_model.fit(
    X,
    all_labels,
    epochs=15,
    batch_size=BATCH_SIZE,
    verbose=1
)

# =====================================
# 8. Save Model
# =====================================

final_model.save(MODEL_PATH)

print("\nModel saved successfully!")
print("Path:", MODEL_PATH)

print("\nFlower Classes:")
for index, name in enumerate(classes):
    print(index, name)

print("\nCross-validation scores:")
for index, score in enumerate(fold_accuracies, 1):
    print(f"Fold {index}: {score * 100:.2f}%")

print(f"\nAverage Cross Validation Accuracy: {mean_accuracy * 100:.2f}%")
