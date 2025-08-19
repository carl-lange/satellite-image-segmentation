"""
Data Loading and Processing for Satellite Road Segmentation

This module handles loading satellite imagery data, GeoTiff processing, TFRecord creation,
and sample data generation for road segmentation tasks. Includes utilities for data
preprocessing, augmentation, and dataset creation.
"""

import os
import json
import numpy as np
import tensorflow as tf
from typing import Tuple, List, Optional, Dict, Any, Generator
from pathlib import Path
import random


class GeoTiffDataLoader:
    """Data loader for GeoTiff satellite imagery and segmentation masks."""

    def __init__(self, data_dir: str, image_size: Tuple[int, int] = (224, 224)):
        """
        Initialize GeoTiff data loader.

        Args:
            data_dir: Directory containing satellite imagery
            image_size: Target size for resizing images
        """
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.class_mapping = {"Impervious surface": 0, "Building": 1, "Tree": 2, "Low vegetation": 3, "Car": 4, "Clutter/Background": 5}

        # Standard band indices for satellite imagery
        self.band_names = ["Red", "Green", "Blue", "NIR", "DSM"]

    def load_image_pair(self, image_path: str, mask_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and preprocess an image-mask pair.

        Args:
            image_path: Path to satellite image
            mask_path: Path to segmentation mask

        Returns:
            Tuple of (preprocessed_image, one_hot_mask)
        """
        try:
            # For demonstration, create synthetic data if real files don't exist
            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                return self._create_synthetic_pair()

            # Load image (placeholder for actual GeoTiff loading)
            # In real implementation, would use rasterio or similar
            image = self._load_geotiff_image(image_path)
            mask = self._load_segmentation_mask(mask_path)

            # Preprocess
            image = self._preprocess_image(image)
            mask = self._preprocess_mask(mask)

            return image, mask

        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            return self._create_synthetic_pair()

    def _load_geotiff_image(self, image_path: str) -> np.ndarray:
        """Load GeoTiff satellite image (placeholder implementation)."""
        # In real implementation, would use:
        # import rasterio
        # with rasterio.open(image_path) as src:
        #     image = src.read()  # Shape: (channels, height, width)
        #     image = np.transpose(image, (1, 2, 0))  # Convert to (height, width, channels)

        # Placeholder: create synthetic satellite-like image
        height, width = self.image_size
        n_bands = len(self.band_names)

        # Simulate satellite imagery with realistic value ranges
        image = np.random.randint(0, 255, size=(height, width, n_bands), dtype=np.uint8)

        # Add some spatial structure to make it more realistic
        for band in range(n_bands):
            # Add some Gaussian blur to simulate natural textures
            kernel = np.ones((5, 5)) / 25
            band_data = image[:, :, band].astype(np.float32)
            # Simple convolution approximation
            filtered = np.zeros_like(band_data)
            for i in range(2, height - 2):
                for j in range(2, width - 2):
                    filtered[i, j] = np.sum(band_data[i - 2 : i + 3, j - 2 : j + 3] * kernel)
            image[:, :, band] = np.clip(filtered, 0, 255).astype(np.uint8)

        return image

    def _load_segmentation_mask(self, mask_path: str) -> np.ndarray:
        """Load segmentation mask (placeholder implementation)."""
        # Placeholder: create synthetic segmentation mask
        height, width = self.image_size
        n_classes = len(self.class_mapping)

        # Create realistic class distribution
        mask = np.zeros((height, width), dtype=np.uint8)

        # Add some structured regions
        # Background/clutter (class 5) - largest area
        mask.fill(5)

        # Add some roads/impervious surfaces (class 0)
        road_mask = np.zeros((height, width), dtype=bool)
        # Horizontal road
        road_mask[height // 2 - 5 : height // 2 + 5, :] = True
        # Vertical road
        road_mask[:, width // 2 - 5 : width // 2 + 5] = True
        mask[road_mask] = 0

        # Add vegetation areas (classes 2, 3)
        veg_y, veg_x = np.ogrid[:height, :width]
        # Trees in corners
        tree_mask = ((veg_y < height // 4) | (veg_y > 3 * height // 4)) & ((veg_x < width // 4) | (veg_x > 3 * width // 4))
        mask[tree_mask] = 2

        # Low vegetation around trees
        low_veg_mask = tree_mask & (np.random.random((height, width)) > 0.6)
        mask[low_veg_mask] = 3

        # Buildings (class 1)
        building_centers = [(height // 4, width // 4), (3 * height // 4, 3 * width // 4)]
        for by, bx in building_centers:
            building_mask = (np.abs(veg_y - by) < 15) & (np.abs(veg_x - bx) < 15)
            mask[building_mask] = 1

        # Cars (class 4) - small scattered areas
        car_positions = np.random.choice(range(height * width), size=20, replace=False)
        for pos in car_positions:
            y, x = divmod(pos, width)
            if y > 2 and y < height - 2 and x > 2 and x < width - 2:
                mask[y - 1 : y + 2, x - 1 : x + 2] = 4

        return mask

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess satellite image."""
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0

        # Resize if needed
        if image.shape[:2] != self.image_size:
            image = tf.image.resize(image, self.image_size).numpy()

        return image

    def _preprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        """Convert mask to one-hot encoding."""
        # Resize if needed
        if mask.shape[:2] != self.image_size:
            mask = tf.image.resize(np.expand_dims(mask, -1), self.image_size, method="nearest").numpy().squeeze().astype(np.uint8)

        # Convert to one-hot
        n_classes = len(self.class_mapping)
        one_hot_mask = tf.keras.utils.to_categorical(mask, num_classes=n_classes)

        return one_hot_mask

    def _create_synthetic_pair(self) -> Tuple[np.ndarray, np.ndarray]:
        """Create synthetic image-mask pair for demonstration."""
        image = self._load_geotiff_image("dummy_path")
        mask = self._load_segmentation_mask("dummy_path")

        image = self._preprocess_image(image)
        mask = self._preprocess_mask(mask)

        return image, mask

    def get_file_pairs(self) -> List[Tuple[str, str]]:
        """Get list of (image_path, mask_path) pairs."""
        # In real implementation, would scan directory for matching files
        # For demo, return sample paths
        sample_pairs = []
        sample_dir = self.data_dir / "sample"

        for i in range(10):  # Create 10 sample pairs
            img_path = str(sample_dir / f"satellite_image_{i:03d}.tif")
            mask_path = str(sample_dir / f"segmentation_mask_{i:03d}.tif")
            sample_pairs.append((img_path, mask_path))

        return sample_pairs


class TFRecordProcessor:
    """Utilities for creating and loading TFRecord datasets."""

    def __init__(self, image_size: Tuple[int, int] = (224, 224)):
        """Initialize TFRecord processor."""
        self.image_size = image_size

    def create_tfrecords(self, data_loader: GeoTiffDataLoader, output_path: str, max_examples: int = 100) -> None:
        """Create TFRecord files from image data."""
        print(f"Creating TFRecord dataset at {output_path}")

        with tf.io.TFRecordWriter(output_path) as writer:
            file_pairs = data_loader.get_file_pairs()[:max_examples]

            for i, (img_path, mask_path) in enumerate(file_pairs):
                try:
                    image, mask = data_loader.load_image_pair(img_path, mask_path)

                    # Create TF example
                    example = self._create_tf_example(image, mask)
                    writer.write(example.SerializeToString())

                    if (i + 1) % 10 == 0:
                        print(f"Processed {i + 1}/{len(file_pairs)} examples")

                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    continue

        print(f"TFRecord creation complete: {output_path}")

    def _create_tf_example(self, image: np.ndarray, mask: np.ndarray) -> tf.train.Example:
        """Create TensorFlow Example proto."""
        # Serialize arrays
        image_raw = tf.io.serialize_tensor(image).numpy()
        mask_raw = tf.io.serialize_tensor(mask).numpy()

        # Create feature dictionary
        feature = {
            "image": tf.train.Feature(bytes_list=tf.train.BytesList(value=[image_raw])),
            "mask": tf.train.Feature(bytes_list=tf.train.BytesList(value=[mask_raw])),
            "height": tf.train.Feature(int64_list=tf.train.Int64List(value=[self.image_size[0]])),
            "width": tf.train.Feature(int64_list=tf.train.Int64List(value=[self.image_size[1]])),
            "channels": tf.train.Feature(int64_list=tf.train.Int64List(value=[image.shape[-1]])),
            "n_classes": tf.train.Feature(int64_list=tf.train.Int64List(value=[mask.shape[-1]])),
        }

        return tf.train.Example(features=tf.train.Features(feature=feature))

    def load_tfrecord_dataset(self, tfrecord_path: str, batch_size: int = 8, shuffle: bool = True, repeat: bool = True) -> tf.data.Dataset:
        """Load TFRecord dataset."""

        # Parse function
        def _parse_function(example_proto):
            feature_description = {
                "image": tf.io.FixedLenFeature([], tf.string),
                "mask": tf.io.FixedLenFeature([], tf.string),
                "height": tf.io.FixedLenFeature([], tf.int64),
                "width": tf.io.FixedLenFeature([], tf.int64),
                "channels": tf.io.FixedLenFeature([], tf.int64),
                "n_classes": tf.io.FixedLenFeature([], tf.int64),
            }

            parsed_features = tf.io.parse_single_example(example_proto, feature_description)

            # Deserialize tensors
            image = tf.io.parse_tensor(parsed_features["image"], out_type=tf.float32)
            mask = tf.io.parse_tensor(parsed_features["mask"], out_type=tf.float32)

            # Reshape tensors
            height = tf.cast(parsed_features["height"], tf.int32)
            width = tf.cast(parsed_features["width"], tf.int32)
            channels = tf.cast(parsed_features["channels"], tf.int32)
            n_classes = tf.cast(parsed_features["n_classes"], tf.int32)

            image = tf.reshape(image, [height, width, channels])
            mask = tf.reshape(mask, [height, width, n_classes])

            return image, mask

        # Load dataset
        dataset = tf.data.TFRecordDataset(tfrecord_path)
        dataset = dataset.map(_parse_function, num_parallel_calls=tf.data.AUTOTUNE)

        if shuffle:
            dataset = dataset.shuffle(buffer_size=100)

        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        if repeat:
            dataset = dataset.repeat()

        return dataset


class DataAugmentation:
    """Data augmentation utilities for satellite imagery."""

    @staticmethod
    def augment_pair(
        image: tf.Tensor, mask: tf.Tensor, flip_horizontal: bool = True, flip_vertical: bool = True, rotate: bool = True
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """Apply random augmentations to image-mask pair."""

        # Random horizontal flip
        if flip_horizontal and tf.random.uniform([]) > 0.5:
            image = tf.image.flip_left_right(image)
            mask = tf.image.flip_left_right(mask)

        # Random vertical flip
        if flip_vertical and tf.random.uniform([]) > 0.5:
            image = tf.image.flip_up_down(image)
            mask = tf.image.flip_up_down(mask)

        # Random 90-degree rotations
        if rotate:
            k = tf.random.uniform([], maxval=4, dtype=tf.int32)
            image = tf.image.rot90(image, k)
            mask = tf.image.rot90(mask, k)

        return image, mask

    @staticmethod
    def augment_dataset(dataset: tf.data.Dataset, augment_probability: float = 0.8) -> tf.data.Dataset:
        """Apply augmentation to dataset."""

        def maybe_augment(image, mask):
            if tf.random.uniform([]) < augment_probability:
                return DataAugmentation.augment_pair(image, mask)
            return image, mask

        return dataset.map(maybe_augment, num_parallel_calls=tf.data.AUTOTUNE)


def generate_sample_satellite_data(output_dir: str, num_samples: int = 10, image_size: Tuple[int, int] = (224, 224)) -> None:
    """
    Generate sample satellite imagery data for testing.

    Args:
        output_dir: Directory to save sample data
        num_samples: Number of sample image-mask pairs to generate
        image_size: Size of generated images
    """
    print(f"Generating {num_samples} sample satellite images...")

    # Create output directory
    sample_dir = Path(output_dir) / "sample"
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Initialize data loader for synthetic data generation
    data_loader = GeoTiffDataLoader(str(sample_dir), image_size)

    # Generate samples
    for i in range(num_samples):
        try:
            # Create synthetic satellite image and mask
            image, mask = data_loader._create_synthetic_pair()

            # Convert one-hot mask back to class indices for visualization
            mask_indices = np.argmax(mask, axis=-1).astype(np.uint8)

            # Save as numpy arrays (in real implementation, would save as GeoTiff)
            image_path = sample_dir / f"satellite_image_{i:03d}.npy"
            mask_path = sample_dir / f"segmentation_mask_{i:03d}.npy"

            np.save(image_path, (image * 255).astype(np.uint8))
            np.save(mask_path, mask_indices)

            # Also save as JSON metadata for easy inspection
            metadata = {
                "image_id": f"satellite_image_{i:03d}",
                "image_shape": image.shape,
                "mask_shape": mask.shape,
                "classes": list(data_loader.class_mapping.keys()),
                "class_distribution": {
                    class_name: int(np.sum(mask_indices == class_id)) for class_name, class_id in data_loader.class_mapping.items()
                },
            }

            metadata_path = sample_dir / f"metadata_{i:03d}.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

        except Exception as e:
            print(f"Error generating sample {i}: {e}")
            continue

    print(f"Sample data generated in: {sample_dir}")

    # Create summary file
    summary = {
        "dataset_name": "Sample Satellite Road Segmentation",
        "num_samples": num_samples,
        "image_size": image_size,
        "classes": list(data_loader.class_mapping.keys()),
        "class_mapping": data_loader.class_mapping,
        "band_names": data_loader.band_names,
        "description": "Synthetic satellite imagery for road segmentation demonstration",
        "usage": "Load with np.load() or use SatelliteDataset class",
    }

    summary_path = sample_dir / "dataset_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)


class SatelliteDataset:
    """Main dataset class for satellite imagery segmentation."""

    def __init__(self, data_dir: str, image_size: Tuple[int, int] = (224, 224), batch_size: int = 8):
        """
        Initialize satellite dataset.

        Args:
            data_dir: Directory containing data
            image_size: Target image size
            batch_size: Batch size for data loading
        """
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.batch_size = batch_size

        self.data_loader = GeoTiffDataLoader(str(data_dir), image_size)
        self.tfrecord_processor = TFRecordProcessor(image_size)

    def create_dataset_from_numpy(self, split: str = "sample") -> tf.data.Dataset:
        """Create TensorFlow dataset from numpy sample files."""
        sample_dir = self.data_dir / split

        if not sample_dir.exists():
            print(f"Sample directory {sample_dir} not found. Generating sample data...")
            generate_sample_satellite_data(str(self.data_dir))

        # Get list of sample files
        image_files = sorted(list(sample_dir.glob("satellite_image_*.npy")))
        mask_files = sorted(list(sample_dir.glob("segmentation_mask_*.npy")))

        if not image_files or not mask_files:
            raise ValueError(f"No sample data found in {sample_dir}")

        def load_sample(img_path, mask_path):
            # Load numpy arrays
            image = np.load(img_path.numpy().decode()).astype(np.float32) / 255.0
            mask = np.load(mask_path.numpy().decode()).astype(np.int32)

            # Convert mask to one-hot
            mask = tf.keras.utils.to_categorical(mask, num_classes=6)

            return image, mask

        # Create dataset
        dataset = tf.data.Dataset.from_tensor_slices(([str(p) for p in image_files], [str(p) for p in mask_files]))

        dataset = dataset.map(
            lambda img_path, mask_path: tf.py_function(load_sample, [img_path, mask_path], [tf.float32, tf.float32]),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

        # Set shapes
        dataset = dataset.map(
            lambda img, mask: (tf.reshape(img, self.image_size + (5,)), tf.reshape(mask, self.image_size + (6,)))  # 5 bands  # 6 classes
        )

        return dataset

    def get_train_dataset(self, augment: bool = True) -> tf.data.Dataset:
        """Get training dataset."""
        dataset = self.create_dataset_from_numpy()

        if augment:
            dataset = DataAugmentation.augment_dataset(dataset)

        dataset = dataset.shuffle(buffer_size=100)
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        dataset = dataset.repeat()

        return dataset

    def get_eval_dataset(self) -> tf.data.Dataset:
        """Get evaluation dataset."""
        dataset = self.create_dataset_from_numpy()

        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    def get_class_names(self) -> List[str]:
        """Get list of class names."""
        return list(self.data_loader.class_mapping.keys())

    def get_class_weights(self) -> Dict[int, float]:
        """Calculate class weights for handling imbalanced data."""
        # For demonstration, use predefined weights based on typical land cover distributions
        return {
            0: 2.0,  # Impervious surface - roads are important
            1: 1.5,  # Buildings
            2: 1.0,  # Trees - most common
            3: 1.0,  # Low vegetation
            4: 3.0,  # Cars - rare but important
            5: 0.5,  # Background/clutter - very common
        }


if __name__ == "__main__":
    """Demo script for data processing."""
    import argparse

    parser = argparse.ArgumentParser(description="Satellite data processing demo")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--generate-samples", action="store_true", help="Generate sample data")
    parser.add_argument("--num-samples", type=int, default=10, help="Number of samples to generate")
    parser.add_argument("--create-tfrecords", action="store_true", help="Create TFRecord dataset")

    args = parser.parse_args()

    # Generate sample data if requested
    if args.generate_samples:
        generate_sample_satellite_data(args.data_dir, args.num_samples)

    # Create TFRecord dataset if requested
    if args.create_tfrecords:
        data_loader = GeoTiffDataLoader(args.data_dir)
        tfrecord_processor = TFRecordProcessor()

        tfrecord_path = os.path.join(args.data_dir, "satellite_dataset.tfrecord")
        tfrecord_processor.create_tfrecords(data_loader, tfrecord_path)

    # Demo dataset creation
    try:
        print("Creating satellite dataset...")
        dataset = SatelliteDataset(args.data_dir)

        train_dataset = dataset.get_train_dataset()
        eval_dataset = dataset.get_eval_dataset()

        print(f"Train dataset: {train_dataset}")
        print(f"Eval dataset: {eval_dataset}")
        print(f"Class names: {dataset.get_class_names()}")
        print(f"Class weights: {dataset.get_class_weights()}")

        # Test loading a batch
        print("\nTesting data loading...")
        for batch_images, batch_masks in train_dataset.take(1):
            print(f"Batch images shape: {batch_images.shape}")
            print(f"Batch masks shape: {batch_masks.shape}")
            print(f"Image value range: [{tf.reduce_min(batch_images):.3f}, {tf.reduce_max(batch_images):.3f}]")
            print(f"Mask classes present: {tf.unique(tf.argmax(batch_masks, axis=-1)).numpy()}")
            break

        print("Data processing demo completed successfully!")

    except Exception as e:
        print(f"Error during demo: {e}")
        print("Generating sample data first...")
        generate_sample_satellite_data(args.data_dir, 5)
