import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # hide INFO and WARNING, show only ERROR

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 15
TRAIN_DIR = r"C:\Users\Akshit Bhedi\OneDrive\Desktop\facemask_detection\Face Mask Dataset\dataset"
TEST_DIR = r"C:\Users\Akshit Bhedi\OneDrive\Desktop\facemask_detection\Face Mask Dataset\dataset"
VAL_DIR = r"C:\Users\Akshit Bhedi\OneDrive\Desktop\facemask_detection\Face Mask Dataset\dataset"
MODEL_SAVE = "mask_detector.h5"

# --- Data generators ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary"
)
val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

# --- Model (transfer learning with MobileNetV2) ---
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False  # freeze feature extractor

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# --- Train ---
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen
)

# --- Save ---
model.save(MODEL_SAVE)
print("Model saved to", MODEL_SAVE)

# --- Plot accuracy/loss ---
plt.plot(history.history['accuracy'], label="train_acc")
plt.plot(history.history['val_accuracy'], label="val_acc")
plt.legend()
plt.show()
