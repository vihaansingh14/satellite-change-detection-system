# Project Requirements & Dependencies

This document provides a detailed breakdown of the libraries used in the Satellite Change Detection System and their specific roles in the pipeline.

## Core Deep Learning
| Library | Purpose |
| :--- | :--- |
| **`torch`** | Core machine learning framework for model definition, training, and inference. |
| **`torchvision`** | Utilities for image processing and pre-trained backbone models (ResNet34). |
| **`segmentation-models-pytorch`** (SMP) | High-level API for segmentation architectures used in Stage 1. |

## Computer Vision & Image Processing
| Library | Purpose |
| :--- | :--- |
| **`opencv-python`** (`cv2`) | Efficient image loading, color space conversion, and geometric transformations. |
| **`albumentations`** | Advanced data augmentation (flips, rotations, brightness) to improve model robustness. |
| **`pydensecrf`** | Conditional Random Fields for post-processing segmentation masks to improve boundary alignment. |

## Geospatial Data Handling
| Library | Purpose |
| :--- | :--- |
| **`rasterio`** | Reading and writing geospatial raster data (GeoTIFF) while preserving coordinate metadata. |
| **`gdal`** | Low-level geospatial library required by Rasterio for complex projection handling. |
| **`shapely`** | Handling building geometries and calculating IoU for complex polygon footprints. |

## Utilities & Logging
| Library | Purpose |
| :--- | :--- |
| **`wandb`** | Experiment tracking, hyperparameter logging, and visual model comparison. |
| **`numpy`** | Numerical operations and array manipulation. |
| **`matplotlib`** | Generating evaluation plots and visualizing results in `logs/visuals/`. |
| **`tqdm`** | Progress bars for long-running training and inference loops. |
| **`scikit-learn`** | Metric calculation (F1-Score, Confusion Matrix) and dataset splitting. |

## Model Export
| Library | Purpose |
| :--- | :--- |
| **`onnx`** | Standard format for cross-platform model deployment. |
| **`onnxruntime`** | High-performance inference engine for running optimized models. |

---

## Installation Note
For standard installation, run:
```bash
pip install -r requirements.txt
```

> [!IMPORTANT]
> **GDAL Installation on Windows**: GDAL can be challenging to install via pip. It is recommended to use `conda install gdal` or download a [pre-compiled wheel](https://www.lfd.uci.edu/~gohlke/pythonlibs/#gdal) if you encounter errors.
