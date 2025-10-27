# Person Classification (Customer vs Employee) using MobileNetV2
# =============================================================

import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

# Paths
DATA_DIR = "person_folder"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# Load dataset
train_ds = image_dataset_from_directory(
    DATA_DIR,
    labels="inferred",
    label_mode="int",   # 0 or 1
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=True,
    validation_split=0.2,
    subset="training",
    seed=42
)

val_ds = image_dataset_from_directory(
    DATA_DIR,
    labels="inferred",
    label_mode="int",
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=True,
    validation_split=0.2,
    subset="validation",
    seed=42
)

# Class names (0 -> customer, 1 -> employee)
class_names = train_ds.class_names
print("Class mapping:", dict(zip(range(len(class_names)), ["customer", "employee"])))

# Optimize dataset loading
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# Normalize images
normalization_layer = layers.Rescaling(1./255)

# Data augmentation
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# Base model (MobileNetV2)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False   # freeze backbone

# Build model
inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = normalization_layer(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
model = models.Model(inputs, outputs)

# Fine-tune (optional: unfreeze last MobileNet layers)
base_model.trainable = True
fine_tune_at = 100  # unfreeze from this layer onwards
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)

# Plot training results
plt.plot(history.history["accuracy"], label="train acc (frozen)")
plt.plot(history.history["val_accuracy"], label="val acc (frozen)")
# plt.plot(range(len(history.history["accuracy"]), 
#                len(history.history["accuracy"]) + len(history_fine.history["accuracy"])),
#          history_fine.history["accuracy"], label="train acc (fine-tune)")
# plt.plot(range(len(history.history["val_accuracy"]), 
#                len(history.history["val_accuracy"]) + len(history_fine.history["val_accuracy"])),
#          history_fine.history["val_accuracy"], label="val acc (fine-tune)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# Save trained model
os.makedirs("saved_model", exist_ok=True)
model.save("saved_model/person_mobilenet_customer_employee.h5")
print("Model saved to saved_model/person_mobilenet_customer_employee.h5")
