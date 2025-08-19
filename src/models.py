"""
Road Segmentation Models for Satellite Imagery

This module contains deep learning models for semantic segmentation of satellite imagery,
specifically designed for road detection and land cover classification. Includes both
simple CNN and advanced U-Net encoder-decoder architectures.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.metrics import CategoricalAccuracy
import numpy as np
from typing import Tuple, List, Optional, Dict, Any


def set_random_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducible results."""
    tf.random.set_seed(seed)
    np.random.seed(seed)


class SimpleSegmentationModel:
    """Simple CNN model for semantic segmentation."""

    def __init__(self, input_shape: Tuple[int, int, int] = (224, 224, 4), n_classes: int = 6, learning_rate: float = 0.001):
        """
        Initialize simple segmentation model.

        Args:
            input_shape: Input image shape (height, width, channels)
            n_classes: Number of segmentation classes
            learning_rate: Learning rate for optimization
        """
        self.input_shape = input_shape
        self.n_classes = n_classes
        self.learning_rate = learning_rate
        self.model = None
        self.history = None

        self._build_model()

    def _build_model(self) -> None:
        """Build the simple CNN segmentation model."""
        model = keras.Sequential(
            [
                # Input layer
                layers.Input(shape=self.input_shape),
                # Simple convolutional layers
                layers.Conv2D(32, kernel_size=3, activation="relu", padding="same"),
                layers.Conv2D(64, kernel_size=3, activation="relu", padding="same"),
                layers.Conv2D(32, kernel_size=3, activation="relu", padding="same"),
                # Output layer with softmax for pixel-wise classification
                layers.Conv2D(self.n_classes, kernel_size=1, activation="softmax", padding="same"),
            ]
        )

        # Compile model
        model.compile(optimizer=Adam(learning_rate=self.learning_rate), loss=CategoricalCrossentropy(), metrics=[CategoricalAccuracy()])

        self.model = model
        print(f"Simple segmentation model built with input shape {self.input_shape}")

    def train(
        self, train_dataset: tf.data.Dataset, val_dataset: tf.data.Dataset, epochs: int = 20, callbacks: Optional[List] = None
    ) -> keras.callbacks.History:
        """Train the model."""
        if callbacks is None:
            callbacks = []

        print(f"Training simple model for {epochs} epochs...")
        self.history = self.model.fit(train_dataset, validation_data=val_dataset, epochs=epochs, callbacks=callbacks, verbose=1)

        return self.history

    def predict(self, x: tf.Tensor) -> tf.Tensor:
        """Make predictions on input data."""
        return self.model.predict(x)

    def evaluate(self, test_dataset: tf.data.Dataset) -> Dict[str, float]:
        """Evaluate model on test dataset."""
        loss, accuracy = self.model.evaluate(test_dataset, verbose=0)
        return {"loss": loss, "accuracy": accuracy}

    def save_weights(self, filepath: str) -> None:
        """Save model weights."""
        self.model.save_weights(filepath)
        print(f"Model weights saved to {filepath}")

    def load_weights(self, filepath: str) -> None:
        """Load model weights."""
        self.model.load_weights(filepath)
        print(f"Model weights loaded from {filepath}")


class UNetSegmentationModel:
    """U-Net encoder-decoder model for semantic segmentation."""

    def __init__(self, input_shape: Tuple[int, int, int] = (224, 224, 5), n_classes: int = 6, learning_rate: float = 0.0005):
        """
        Initialize U-Net segmentation model.

        Args:
            input_shape: Input image shape (height, width, channels)
            n_classes: Number of segmentation classes
            learning_rate: Learning rate for optimization
        """
        self.input_shape = input_shape
        self.n_classes = n_classes
        self.learning_rate = learning_rate
        self.model = None
        self.history = None

        self._build_model()

    def _build_model(self) -> None:
        """Build the U-Net encoder-decoder model."""
        inputs = layers.Input(shape=self.input_shape)

        # Encoder (contracting path)
        conv1 = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
        conv1 = layers.Conv2D(32, 3, activation="relu", padding="same")(conv1)
        pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)

        conv2 = layers.Conv2D(64, 3, activation="relu", padding="same")(pool1)
        conv2 = layers.Conv2D(64, 3, activation="relu", padding="same")(conv2)
        pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)

        conv3 = layers.Conv2D(128, 3, activation="relu", padding="same")(pool2)
        conv3 = layers.Conv2D(128, 3, activation="relu", padding="same")(conv3)
        pool3 = layers.MaxPooling2D(pool_size=(2, 2))(conv3)

        # Bottom (bridge)
        conv4 = layers.Conv2D(256, 3, activation="relu", padding="same")(pool3)
        conv4 = layers.Conv2D(256, 3, activation="relu", padding="same")(conv4)

        # Decoder (expanding path)
        up5 = layers.Conv2DTranspose(128, 2, strides=(2, 2), padding="same")(conv4)
        up5 = layers.concatenate([up5, conv3], axis=3)
        conv5 = layers.Conv2D(128, 3, activation="relu", padding="same")(up5)
        conv5 = layers.Conv2D(128, 3, activation="relu", padding="same")(conv5)

        up6 = layers.Conv2DTranspose(64, 2, strides=(2, 2), padding="same")(conv5)
        up6 = layers.concatenate([up6, conv2], axis=3)
        conv6 = layers.Conv2D(64, 3, activation="relu", padding="same")(up6)
        conv6 = layers.Conv2D(64, 3, activation="relu", padding="same")(conv6)

        up7 = layers.Conv2DTranspose(32, 2, strides=(2, 2), padding="same")(conv6)
        up7 = layers.concatenate([up7, conv1], axis=3)
        conv7 = layers.Conv2D(32, 3, activation="relu", padding="same")(up7)
        conv7 = layers.Conv2D(32, 3, activation="relu", padding="same")(conv7)

        # Output layer
        outputs = layers.Conv2D(self.n_classes, 1, activation="softmax")(conv7)

        # Create model
        self.model = Model(inputs=inputs, outputs=outputs)

        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=self.learning_rate), loss=CategoricalCrossentropy(), metrics=[CategoricalAccuracy()]
        )

        print(f"U-Net model built with input shape {self.input_shape}")

    def train(
        self, train_dataset: tf.data.Dataset, val_dataset: tf.data.Dataset, epochs: int = 20, callbacks: Optional[List] = None
    ) -> keras.callbacks.History:
        """Train the U-Net model."""
        if callbacks is None:
            callbacks = []

        print(f"Training U-Net model for {epochs} epochs...")
        self.history = self.model.fit(train_dataset, validation_data=val_dataset, epochs=epochs, callbacks=callbacks, verbose=1)

        return self.history

    def predict(self, x: tf.Tensor) -> tf.Tensor:
        """Make predictions on input data."""
        return self.model.predict(x)

    def evaluate(self, test_dataset: tf.data.Dataset) -> Dict[str, float]:
        """Evaluate model on test dataset."""
        loss, accuracy = self.model.evaluate(test_dataset, verbose=0)
        return {"loss": loss, "accuracy": accuracy}

    def save_weights(self, filepath: str) -> None:
        """Save model weights."""
        self.model.save_weights(filepath)
        print(f"Model weights saved to {filepath}")

    def load_weights(self, filepath: str) -> None:
        """Load model weights."""
        self.model.load_weights(filepath)
        print(f"Model weights loaded from {filepath}")


class SegmentationPredictor:
    """Utility class for making predictions and visualizing results."""

    def __init__(self, model: Model, class_names: Optional[List[str]] = None):
        """
        Initialize predictor.

        Args:
            model: Trained segmentation model
            class_names: Names of segmentation classes
        """
        self.model = model
        self.class_names = class_names or ["Impervious surface", "Building", "Tree", "Low vegetation", "Car", "Clutter/Background"]
        self.class_colors = [
            [255, 0, 0],  # Red - Impervious surface
            [255, 255, 0],  # Yellow - Building
            [0, 255, 255],  # Cyan - Tree
            [0, 255, 0],  # Green - Low vegetation
            [255, 165, 0],  # Orange - Car
            [128, 128, 128],  # Gray - Clutter/Background
        ]

    def predict_single_image(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict segmentation for a single image.

        Args:
            image: Input image array

        Returns:
            Tuple of (prediction_probabilities, predicted_classes)
        """
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)

        predictions = self.model.predict(image, verbose=0)
        predicted_classes = np.argmax(predictions, axis=-1)

        return predictions[0], predicted_classes[0]

    def visualize_prediction(self, image: np.ndarray, prediction: np.ndarray) -> np.ndarray:
        """
        Create colored visualization of segmentation prediction.

        Args:
            image: Original input image
            prediction: Predicted class labels

        Returns:
            Colored segmentation map
        """
        h, w = prediction.shape
        colored_prediction = np.zeros((h, w, 3), dtype=np.uint8)

        for class_id, color in enumerate(self.class_colors):
            mask = prediction == class_id
            colored_prediction[mask] = color

        return colored_prediction

    def calculate_class_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """
        Calculate per-class metrics.

        Args:
            predictions: Predicted class labels
            targets: True class labels

        Returns:
            Dictionary with per-class accuracy and IoU
        """
        metrics = {}
        n_classes = len(self.class_names)

        for class_id in range(n_classes):
            class_name = self.class_names[class_id]

            # Calculate per-class accuracy
            class_mask = targets == class_id
            if class_mask.sum() > 0:
                class_accuracy = (predictions[class_mask] == class_id).mean()
                metrics[f"{class_name}_accuracy"] = class_accuracy

                # Calculate IoU (Intersection over Union)
                pred_mask = predictions == class_id
                intersection = (class_mask & pred_mask).sum()
                union = (class_mask | pred_mask).sum()
                iou = intersection / union if union > 0 else 0
                metrics[f"{class_name}_iou"] = iou

        # Overall accuracy
        metrics["overall_accuracy"] = (predictions == targets).mean()

        return metrics


def create_model_callbacks(model_name: str, save_best: bool = True) -> List[keras.callbacks.Callback]:
    """
    Create standard callbacks for model training.

    Args:
        model_name: Name for saving model weights
        save_best: Whether to save best model weights

    Returns:
        List of Keras callbacks
    """
    callbacks = []

    if save_best:
        checkpoint = keras.callbacks.ModelCheckpoint(
            filepath=f"models/{model_name}_best.weights.h5", monitor="val_accuracy", save_best_only=True, save_weights_only=True, verbose=1
        )
        callbacks.append(checkpoint)

    # Early stopping
    early_stopping = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1)
    callbacks.append(early_stopping)

    # Reduce learning rate on plateau
    reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1)
    callbacks.append(reduce_lr)

    return callbacks


def calculate_model_size(model: Model) -> Dict[str, Any]:
    """Calculate model size and parameter statistics."""
    total_params = model.count_params()
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "non_trainable_parameters": non_trainable_params,
        "model_size_mb": total_params * 4 / (1024 * 1024),  # Assuming float32
    }
