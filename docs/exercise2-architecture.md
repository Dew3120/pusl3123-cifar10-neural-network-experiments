# Exercise 2: MLP and CNN Architecture Comparison

## 1. Introduction

This section examines the architectures and trainable parameter counts of the Multi-Layer Perceptron (MLP) developed in Exercise 1 and the baseline Convolutional Neural Network (CNN) specified for Exercise 2. Both models process CIFAR-10 images and produce ten output scores corresponding to the dataset classes.

The MLP architecture was verified against the Exercise 1 notebook. The CNN architecture and its layer configurations are based on the specification provided for Exercise 2.

## 2. MLP Architecture

The MLP uses three trainable fully connected layers. Each CIFAR-10 image, originally represented as a tensor of shape (3, 32, 32), is flattened into a vector containing 3,072 values. The network consists of three linear layers with dimensions 3,072 → 512 → 256 → 10. ReLU activation functions follow the first two linear layers, while the final layer produces ten raw class scores (logits).

| Operation | Output Shape | Trainable Parameters |
|---|---|---:|
| Input | (N, 3, 32, 32) | 0 |
| Flatten | (N, 3072) | 0 |
| Linear (3072 → 512) | (N, 512) | 1,573,376 |
| ReLU | (N, 512) | 0 |
| Linear (512 → 256) | (N, 256) | 131,328 |
| ReLU | (N, 256) | 0 |
| Linear (256 → 10) | (N, 10) | 2,570 |
| **Total** | | **1,707,274** |

### MLP Parameter Calculations

Each linear layer contains weights and biases. The parameter count is calculated using:

Parameters = (Input Features × Output Features) + Output Features

- Linear 1: (3072 × 512) + 512 = 1,573,376
- Linear 2: (512 × 256) + 256 = 131,328
- Linear 3: (256 × 10) + 10 = 2,570

Total trainable parameters:

1,573,376 + 131,328 + 2,570 = 1,707,274

The parameter calculations include both weights and biases for each linear layer.

## 3. CNN Architecture

The proposed CNN consists of two convolutional layers and one fully connected output layer. The first convolution transforms the three input channels into 32 feature maps using 3 × 3 filters with padding of one. ReLU introduces non-linearity, while max pooling reduces the spatial dimensions from 32 × 32 to 16 × 16.

The second convolution increases the feature maps from 32 to 64 while maintaining the spatial dimensions through padding. Adaptive average pooling then reduces each feature map to 4 × 4. The resulting tensor is flattened into 1,024 features before passing through the final linear layer, which produces ten class scores.

| Operation | Output Shape | Trainable Parameters |
|---|---|---:|
| Input | (N, 3, 32, 32) | 0 |
| Conv2d (3 → 32) | (N, 32, 32, 32) | 896 |
| ReLU | (N, 32, 32, 32) | 0 |
| MaxPool2d (2) | (N, 32, 16, 16) | 0 |
| Conv2d (32 → 64) | (N, 64, 16, 16) | 18,496 |
| ReLU | (N, 64, 16, 16) | 0 |
| AdaptiveAvgPool2d (4, 4) | (N, 64, 4, 4) | 0 |
| Flatten | (N, 1024) | 0 |
| Linear (1024 → 10) | (N, 10) | 10,250 |
| **Total** | | **29,642** |

### CNN Parameter Calculations

For convolutional layers, the parameter count includes filter weights and biases:

Parameters = Output Channels × (Input Channels × Kernel Height × Kernel Width + 1)

- Conv1: 32 × (3 × 3 × 3 + 1) = 896
- Conv2: 64 × (32 × 3 × 3 + 1) = 18,496

For the fully connected layer:

Parameters = (Input Features × Output Features) + Output Features

- Linear: (1024 × 10) + 10 = 10,250

Total trainable parameters:

896 + 18,496 + 10,250 = 29,642

Convolutional parameters include filter weights and biases. Pooling, activation and flattening operations introduce no trainable parameters.

## 4. Comparison and Feature Learning

The parameter calculations show a substantial difference between the two architectures. The MLP contains 1,707,274 trainable parameters, whereas the CNN contains 29,642. Therefore, the MLP has approximately 57.6 times more trainable parameters than the CNN.

The main architectural difference is how the models process image information. Although flattening preserves the original pixel values and their ordering, it removes the explicit two-dimensional spatial arrangement of the image. The MLP's fully connected layers do not explicitly exploit local relationships between neighbouring pixels or share weights across different image positions.

In contrast, CNN filters examine small local regions of an image and apply the same learned weights across different spatial locations. This weight sharing allows the network to identify patterns such as edges and textures at different positions. Pooling reduces feature-map dimensions while retaining important responses, helping to create more compact representations. Subsequent convolutional layers can combine previously learned features to identify more complex visual patterns.

However, parameter counts alone do not establish which architecture is faster, uses less memory or achieves higher classification accuracy. Differences in connectivity, pooling operations and classifier structure also influence model behaviour. Actual training and evaluation results are needed to compare their classification performance and generalisation.

## 5. Conclusion

The MLP and CNN provide two different approaches to CIFAR-10 image classification. The MLP uses fully connected layers, whereas the CNN incorporates local feature extraction and shared convolutional weights. Their parameter counts highlight the differences in their architectures. Their actual performance will be assessed using the experimental results from Exercise 2.

## References and Sources

- Exercise 1: `exercise1_mlp.ipynb` – MLP architecture.
- Exercise 2: CNN baseline architecture specification provided by the group leader.
- PyTorch documentation: https://pytorch.org/docs/stable/nn.html