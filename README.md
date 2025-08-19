# Satellite Road Segmentation - DAT410 Assignment 5

A university coursework project investigating semantic segmentation of satellite imagery using deep learning models, with a focus on validating the MOSAIKS spatial splitting methodology on the Potsdam dataset.

This repository is an excerpt from the course project. Thus, the data set is represented by sample images, and not all code is included.


**Authors**: Carl Lange (carllang@chalmers.se), Pietro Rosso (pietroro@chalmers.se)  
**Course**: DAT410 - Design of AI systems\
**Institution**: Chalmers University of Technology

## Project Overview

This project implements and compares two deep learning architectures for pixel-wise semantic segmentation of multi-spectral satellite imagery from the Potsdam dataset. The main research focus is validating the MOSAIKS checkerboard spatial splitting methodology proposed by Rolf et al. (2021) for robust geographical generalization.

### Key Contributions

1. **Comparative Model Analysis**: Implementation of Simple CNN vs Encoder-Decoder (U-Net) architectures
2. **Spatial Generalization Study**: Validation of checkerboard splitting with different δ values (0.0005, 0.002, 0.02 degrees)
3. **Multi-Spectral Processing**: Effective use of 5-band satellite imagery (RGB + Elevation + Infrared)
4. **Academic Validation**: Reproduction and analysis of MOSAIKS methodology on urban satellite data

## Dataset & Performance

### Potsdam Dataset
- **Samples**: 5,000 GeoTIFF images randomly selected
- **Image Size**: 224×224 pixels
- **Bands**: 5 channels (Red, Green, Blue, Elevation, Infrared)
- **Classes**: 6 land cover types (Impervious surface, Building, Tree, Low vegetation, Car, Clutter/Background)
- **Geographic Coverage**: Small region (0.016° latitude × 0.02° longitude range)

### Model Performance

| Model | Validation Accuracy | Test Accuracy | Parameters | Training Time |
|-------|-------------------|---------------|------------|---------------|
| Simple CNN | 62.03% | - | 2,960 | 20 epochs |
| Encoder-Decoder (U-Net) | 75.07% | **75.77%** | Larger | 20 epochs |

### Spatial Generalization Results (Encoder-Decoder)

| δ (degrees) | Validation Accuracy | Test Accuracy | Spatial Distance |
|-------------|-------------------|---------------|------------------|
| 0.0005 | 73.35% | 73.44% | Smallest |
| 0.002 | **75.11%** | **75.30%** | Medium |
| 0.02 | 74.20% | 74.29% | Largest |

**Key Finding**: Model demonstrates robust spatial generalization across different checkerboard grid sizes, validating MOSAIKS methodology on this urban dataset.

## Architecture Details

### Simple CNN Model
- **Architecture**: 3 convolutional layers with ReLU activation
- **Input**: 4 bands (RGB + Elevation)
- **Parameters**: 2,960 total
- **Loss**: Categorical cross-entropy
- **Optimizer**: Adam (lr=0.001)

### Encoder-Decoder Model (U-Net)
- **Architecture**: Encoder-decoder with skip connections forming U-shape
- **Input**: 5 bands (RGB + Elevation + Infrared)  
- **Encoder**: Progressive downsampling with max pooling
- **Decoder**: Upsampling with transpose convolutions
- **Skip Connections**: Connect corresponding encoder-decoder layers
- **Loss**: Categorical cross-entropy
- **Optimizer**: Adam



## Implementation Details

### Data Pipeline
- **Preprocessing**: TFRecord serialization for efficient batch loading
- **Augmentation**: Random flips (horizontal/vertical) and 90° rotations
- **Cross-validation**: 5-fold split (60% train, 20% validation, 20% test)
- **Batch Size**: 64 samples per batch

### MOSAIKS Spatial Splitting
The checkerboard splitting methodology divides geographical regions into alternating train/test squares:

1. **Grid Creation**: Divide lat/long coordinates by δ parameter
2. **Checkerboard Pattern**: Assign squares based on (lat_index + long_index) % 2
3. **Spatial Separation**: Ensures train and test samples come from different geographic regions

### Key Findings
- **Spatial Robustness**: Model performance remains stable across different δ values (73-75% accuracy range)
- **Limited Geographic Variation**: Small Potsdam region shows minimal spatial dependency
- **Channel Importance**: Infrared band significantly improves U-Net performance over Simple CNN
- **Architecture Impact**: Skip connections in U-Net provide substantial accuracy gains

## File Structure

```
road-segmentation-satellite/
├── src/
│   ├── main.py          # CLI interface and training orchestration
│   ├── models.py        # Model architectures (Simple CNN, U-Net)
│   └── data.py          # Data loading, preprocessing, TFRecord handling
├── data/
│   └── sample/          # Sample dataset and metadata
├── results/             # Training plots and semantic map predictions
├── semantic_segmentation_lab_report.pdf  # Full academic report
├── pyproject.toml       # Poetry dependency management
└── README.md           # This file
```

## Research Context

This work builds upon:
- **MOSAIKS Method**: Rolf et al. (2021) - "A generalizable and accessible approach to machine learning with global satellite imagery"
- **U-Net Architecture**: Originally designed for biomedical image segmentation
- **Potsdam Dataset**: ISPRS benchmark for urban semantic segmentation

### Academic Significance
The project validates that deep learning models trained on satellite imagery can generalize across different spatial regions within urban environments, supporting the use of geographically-aware train/test splits for robust model evaluation.

## Requirements

- Python 3.12+
- TensorFlow 2.18.0
- Poetry for dependency management
- Optional: GPU support for faster training

## Citations

```
Rolf, E., Proctor, J., Carleton, T., Bolliger, I., Shankar, V., Ishihara, M., ... & Hsiang, S. (2021). 
A generalizable and accessible approach to machine learning with global satellite imagery. 
Nature communications, 12(1), 4392.
```

## License

This project is developed for educational purposes as part of university coursework. See LICENSE file for details.

---

**Note**: This is an academic project demonstrating semantic segmentation techniques on satellite imagery. The focus is on validating spatial generalization methodologies rather than production deployment. All results and code are provided for educational reference.
