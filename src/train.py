"""
DT09 - Smart Waste: Train 3 models (SVM, Custom CNN, MobileNetV2)
Chạy: python src/train.py
Yêu cầu: data_split/ và class_names.json đã có sẵn trong thư mục gốc
"""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import cv2
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SPLIT_ROOT = Path("data_split")

with open("class_names.json", encoding="utf-8") as f:
    meta = json.load(f)
CLASS_NAMES = meta["class_names"]
CLASS_WEIGHT = {int(k): float(v) for k, v in meta["class_weight"].items()}

# Load datasets
train_ds = tf.keras.utils.image_dataset_from_directory(
    str(SPLIT_ROOT / "train"), image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="categorical", shuffle=True, seed=42)
val_ds = tf.keras.utils.image_dataset_from_directory(
    str(SPLIT_ROOT / "val"), image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="categorical", shuffle=False)
test_ds = tf.keras.utils.image_dataset_from_directory(
    str(SPLIT_ROOT / "test"), image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="categorical", shuffle=False)
assert train_ds.class_names == CLASS_NAMES

norm = layers.Rescaling(1.0 / 255)
train_ds = train_ds.map(lambda x, y: (norm(x), y)).cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(lambda x, y: (norm(x), y)).cache().prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.map(lambda x, y: (norm(x), y)).cache().prefetch(tf.data.AUTOTUNE)

# Train MobileNetV2
base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base.trainable = False
model = keras.Sequential([base, layers.GlobalAveragePooling2D(), layers.Dropout(0.3), layers.Dense(6, activation="softmax")])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=10, class_weight=CLASS_WEIGHT)
model.save("models/best_model.keras")
print("Đã lưu models/best_model.keras")
