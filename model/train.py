"""
Training script for crop disease classifier.
Uses MobileNetV2 transfer learning on the PlantVillage dataset.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


def load_data():
    """Load and split the PlantVillage dataset."""
    print(f"Loading data from {DATA_DIR}...")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=42,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=42,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )

    # prefetch for performance
    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    print(f"Found {len(train_ds)} training batches, {len(val_ds)} validation batches")
    return train_ds, val_ds


def build_model():
    """Build MobileNetV2 model with custom classification head."""
    # data augmentation layer
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.1),
    ])

    # load pretrained MobileNetV2
    base_model = MobileNetV2(
        input_shape=IMG_SHAPE,
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    # build full model
    inputs = layers.Input(shape=IMG_SHAPE)
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    print(f"Model built. Total params: {model.count_params():,}")
    return model, base_model


def plot_history(history, save_path=None):
    """Plot training accuracy and loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["accuracy"], label="Train")
    ax1.plot(history["val_accuracy"], label="Validation")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(history["loss"], label="Train")
    ax2.plot(history["val_loss"], label="Validation")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved plot to {save_path}")
    plt.show()


def train():
    """Main training loop with transfer learning + fine-tuning."""
    train_ds, val_ds = load_data()
    model, base_model = build_model()

    # --- Phase 1: Train classification head ---
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]

    print("\n--- Phase 1: Training classification head ---")
    history1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

    # --- Phase 2: Fine-tune last 30 layers of base model ---
    print("\n--- Phase 2: Fine-tuning base model ---")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # TODO: maybe add tensorboard callback here
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    callbacks.append(ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True, verbose=1))

    history2 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=callbacks,
    )

    # merge histories for plotting
    full_history = {}
    for key in history1.history:
        full_history[key] = history1.history[key] + history2.history[key]

    # save
    np.save(HISTORY_PATH, full_history)
    model.save(MODEL_SAVE_PATH)
    print(f"\nModel saved to {MODEL_SAVE_PATH}")

    plot_path = os.path.join(os.path.dirname(MODEL_SAVE_PATH), "training_curves.png")
    plot_history(full_history, save_path=plot_path)

    # print final metrics
    val_loss, val_acc = model.evaluate(val_ds)
    print(f"\nFinal validation accuracy: {val_acc:.4f}")
    print(f"Final validation loss: {val_loss:.4f}")


if __name__ == "__main__":
    train()
