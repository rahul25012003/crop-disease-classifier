"""
Image preprocessing utilities for the crop disease classifier.
"""

import cv2
import numpy as np
from PIL import Image
import tensorflow as tf


def load_and_resize(image_path, target_size=(224, 224)):
    """Load an image and resize it to the target dimensions."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    return img


def normalize_image(img):
    """Normalize pixel values to [-1, 1] range (MobileNetV2 expects this)."""
    return tf.keras.applications.mobilenet_v2.preprocess_input(
        img.astype(np.float32)
    )


def apply_augmentation(img):
    """Apply random augmentations to a single image (numpy array).
    Used for offline augmentation / testing, not during training pipeline.
    """
    # random horizontal flip
    if np.random.random() > 0.5:
        img = cv2.flip(img, 1)

    # random rotation (-15 to 15 degrees)
    angle = np.random.uniform(-15, 15)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # random brightness
    brightness = np.random.uniform(0.8, 1.2)
    img = np.clip(img * brightness, 0, 255).astype(np.uint8)

    return img


def pil_to_array(pil_image, target_size=(224, 224)):
    """Convert a PIL Image to a preprocessed numpy array."""
    img = pil_image.convert("RGB").resize(target_size)
    return np.array(img)
