# Image Classification with PyTorch

This directory contains a standalone Python script demonstrating the implementation and training of a custom Convolutional Neural Network (CNN) using PyTorch. The architecture and training pipeline were developed to perform image classification, specifically handling subsets of the COCO (Common Objects in Context) dataset.

## Methodology

The codebase isolates the core model architecture, the data augmentation pipeline, and the training loop into a modularised script. This separates the execution logic from the exploratory data analysis and experimentaion found in the original Jupyter Notebooks.

### Data Augmentation Strategy
To mitigate the risk of overfitting, which is a primary concern when training networks on limited subsets, a robust data augmentation pipeline is applied during the training phase. This ensures the network continue to learn general patterns instead othe noise in this particular subset of images. The strategy includes:
* **Random Horizontal Flipping & Rotation:** Introduces spatial variance, ensuring the network generalises across different object orientations rather than memorising positional bias.

* **Color Jittering:** Randomly adjusts brightness, contrast, and saturation to reduce the model's sensitivity to specific lighting conditions.

* **Standardised Normalisation:** Applies ImageNet mean and standard deviation scaling to stabilise gradient descent and accelerate convergence.

### Architecture and Training
The network utilises a sequential block structure consisting of 2D Convolutions, ReLU activations, and Max Pooling, followed by a fully connected classifier. Dropout (p=0.5) is applied immediately before the linear layers to provide additional regularisation. The training loop integrates standard evaluation phases per epoch to continuously monitor validation metrics.