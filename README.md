# SGMR-UNet
A lightweight 3D segmentation network for pelvic radiotherapy targets.
# SGMR-UNet

A Lightweight 3D Network with Spatial-Guided Convolution and Multi-Group Feature Recalibration for Pelvic Radiotherapy Target Segmentation.

## Introduction

SGMR-UNet is a lightweight three-dimensional medical image segmentation network designed for automatic delineation of pelvic radiotherapy target volumes.

The proposed network incorporates two key modules:

- **SGConv:** Spatial-Guided Convolution for enhanced spatial feature extraction.
- **MGCRB:** Multi-Group Channel-Reduced Recalibration Block for global context-guided feature recalibration.

The network was evaluated on cervical cancer planning target volume (PTV) and rectal cancer clinical target volume (CTV) segmentation tasks.

## Network Architecture

![SGMR-UNet](figures/architecture.png)

## Environment

- Python
- PyTorch 2.5.1
- MONAI
- NumPy
- SciPy
- SimpleITK
- Matplotlib
- tqdm

## Installation

```bash
pip install -r requirements.txt
```

## Data Preprocessing

The preprocessing scripts are provided in the `preprocessing` directory.

The processed images and labels are stored as NumPy arrays in the format:

`[N, C, D, H, W]`

## Training

Configure the dataset paths and training parameters in `train.py`, then run:

```bash
python train.py
```

## Evaluation

Configure the trained model checkpoint and test dataset paths in `test.py`, then run:

```bash
python test.py
```

The evaluation metrics include the Dice similarity coefficient, 95th-percentile Hausdorff distance, and average surface distance.

## Data Availability

Clinical imaging data are not included in this repository. Access to the datasets is subject to the applicable institutional regulations and dataset usage agreements.

## Citation

Bibliographic information will be updated upon publication of the associated paper.
