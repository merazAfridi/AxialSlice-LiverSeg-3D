# High Resolution Liver Segmentation in 3D CT Volumes via Axial Slice Modeling

## Overview

This project aims to segment liver regions from 3D CT scan volumes using state-of-the-art deep learning techniques. By utilizing semantic segmentation models, we identify liver tissue within medical imaging data, which can provide valuable insights for clinical diagnosis, surgical planning, and treatment monitoring.

The project implements and compares many deep learning architectures to determine the most effective approach for accurate liver segmentation. All models leverage transfer learning with ImageNet pre-trained encoders to enhance feature extraction capabilities.

---

## Dataset

### Source
- **Dataset**: Medical Segmentation Decathlon - Liver Task (Task03_Liver_rs)
- **Kaggle Source**: [`prathamgrover/3d-liver-segmentation`](https://www.kaggle.com/datasets/prathamgrover/3d-liver-segmentation/data)
- **Dataset Size**: ~2.16 GB (compressed)
- **Format**: 3D NIfTI volumes (.nii/.nii.gz files)
- **Modality**: Computed Tomography (CT) scans

### Dataset Characteristics

| Property | Value |
|----------|-------|
| Total 3D Volumes Used | 50 volumes |
| Total 2D Slices Extracted | 4,173 slices |
| Original Volume Format | Variable 3D dimensions (H×W×D) |
| Processed Image Size | 256×256 pixels |
| Input Channels | 1 (grayscale) |
| Classes | 2 (Background + Liver) |

### Data Split

| Split | Slices | Percentage |
|-------|--------|------------|
| Training | 3,548 | 85% |
| Validation | 417 | 10% |
| Test | 208 | 5% |

---

## Preprocessing

To prepare the data for model training, the following preprocessing steps were applied:

### 3D-to-2D Slice Extraction
- **Axial Slicing**: 3D NIfTI volumes were transposed to (D, H, W) format and sliced along the axial plane
- **Positive Slice Filtering**: Only slices containing liver tissue (label > 0) were retained, eliminating empty/background-only slices
- **Label Consolidation**: Tumor labels (class 2) were merged with liver labels (class 1) for binary segmentation

### Image Preprocessing
- **Image Resizing**: All slices resized to 256×256 pixels using Albumentations
- **Intensity Normalization**: 
  - Negative values clipped to 0
  - Pixel values scaled to [0, 1] range
- **Tensor Conversion**: Images converted to PyTorch tensors with channel-first format (C, H, W)

### Data Augmentation
While basic preprocessing was applied, the following augmentation strategies were considered:
- Resize transformation to standardize input dimensions
- Tensor conversion with proper channel ordering

---

## Model Architectures


### 1. DeepLabV3Plus + ConvNeXtV2 Base
- **Architecture**: DeepLabV3+ with Atrous Spatial Pyramid Pooling (ASPP)
- **Encoder**: ConvNeXtV2 Base (via timm library)
- **Encoder Weights**: ImageNet pre-trained (FCMAE fine-tuned)
- **Decoder Channels**: 256
- **Atrous Rates**: (12, 24, 36)
- **Auxiliary Head**: Enabled for deep supervision

### 2. DeepLabV3Plus + ResNet101
- **Architecture**: DeepLabV3+ with ASPP decoder
- **Encoder**: ResNet101
- **Encoder Weights**: ImageNet pre-trained
- **Output Stride**: 16

### 3. U-Net + VGG19 with Batch Normalization
- **Architecture**: Classic U-Net with skip connections
- **Encoder**: VGG19 with Batch Normalization
- **Encoder Weights**: ImageNet pre-trained
- **Design**: Symmetric encoder-decoder with concatenation-based skip connections

### 4. U-Net++ + EfficientNet B0
- **Architecture**: U-Net++ (Nested U-Net) with dense skip pathways
- **Encoder**: EfficientNet B0 (via timm)
- **Encoder Weights**: ImageNet pre-trained
- **Feature**: Multiple levels of nested skip connections for better feature fusion

### 5. U-Net++ + ResNet101
- **Architecture**: U-Net++ with dense skip connections
- **Encoder**: ResNet101
- **Encoder Weights**: ImageNet pre-trained
- **Feature**: Combines deep residual learning with nested architecture

---

## Loss Function & Optimizer

### Loss Function
- **Type**: Cross-Entropy Loss (`nn.CrossEntropyLoss`)
- **Purpose**: Multi-class pixel-wise classification (Background vs. Liver)

### Optimizer Configuration
- **Optimizer**: Adam
- **Learning Rate**: 3×10⁻⁴
- **Weight Decay**: 1×10⁻⁵ (L2 regularization)

### Evaluation Metric
- **Primary Metric**: Dice Coefficient (Sørensen–Dice similarity)
- **Formula**: Dice = 2|A ∩ B| / (|A| + |B|)
- **Interpretation**: Measures overlap between predicted and ground truth masks

---

## Training Setup

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Epochs | 10 |
| Batch Size | 16 |
| Image Size | 256×256 |
| Number of Workers | 4 |
| Pin Memory | Enabled |
| Random Seed | 42 |



---

## Evaluation Results

### Test Set Performance Comparison

| Rank | Model | Encoder | Test Loss | Test Dice | Best Val Dice |
|:----:|-------|---------|:---------:|:---------:|:-------------:|
| **1st** | **U-Net++ + ResNet101** | ResNet101 | **0.00584** | **0.94341** | **0.9731** |
| 2nd | U-Net + VGG19 BN | VGG19_BN | 0.00594 | 0.93806 | 0.9721 |
| 3rd | U-Net++ + EfficientNet B0 | EfficientNet B0 | 0.00652 | 0.93272 | 0.9713 |
| 4th | DeepLabV3Plus + ResNet101 | ResNet101 | 0.00705 | 0.92177 | 0.9695 |
| 5th | DeepLabV3Plus + ConvNeXtV2 | ConvNeXtV2 Base | 0.01158 | 0.88732 | 0.9484 |



The **U-Net++ + ResNet101** model achieved the highest performance with:
- **Test Dice Score**: 0.94341 (94.34% overlap with ground truth)
- **Test Loss**: 0.00584 (lowest among all models)
- **Best Validation Dice**: 0.9731

---

## Insights & Challenges

### Key Findings

1. **Architecture Performance**: 
   - U-Net++ variants consistently outperformed DeepLabV3+ models
   - The nested skip connections in U-Net++ provide better feature fusion for medical image segmentation

2. **Encoder Impact**:
   - ResNet101 backbone showed superior performance across different architectures
   - Deeper encoders (ResNet101) captured more complex features than lighter alternatives (EfficientNet B0)

3. **Transfer Learning Effectiveness**:
   - ImageNet pre-training significantly accelerated convergence
   - All models achieved >95% validation Dice within first few epochs

### Challenges

1. **Limited Training Data**: 
   - Only 50 volumes (4,173 slices) used for training
   - Expanding to full dataset (131 volumes) could improve generalization

2. **3D Context Loss**:
   - 2D slice-based approach loses inter-slice spatial relationships
   - 3D architectures (3D U-Net, V-Net) could potentially perform better

3. **Class Imbalance**:
   - Liver regions occupy small portion of each slice
   - Handled implicitly by Dice-based evaluation, but could benefit from weighted losses

4. **Boundary Precision**:
   - Fine liver boundaries remain challenging
   - Post-processing techniques (CRF, morphological operations) could refine edges

---

## Conclusion

This project successfully demonstrates the application of deep learning for automated liver segmentation from CT scans. The **U-Net++ with ResNet101 encoder** emerged as the best-performing model, achieving a **Test Dice score of 0.9434** (94.34% overlap accuracy).

Key takeaways:
- U-Net++ architecture with dense skip connections excels at medical image segmentation
- Deeper encoders (ResNet101) provide better feature extraction for complex anatomical structures
- Transfer learning from ImageNet enables rapid convergence even with limited medical imaging data

The models developed in this project can serve as a foundation for clinical applications in liver disease diagnosis, surgical planning, and treatment response monitoring.

---

## Tools & Libraries

### Hardware
- **Platform**: Kaggle Notebooks / Google Collab
- **GPU**: NVIDIA GPU with CUDA support

### Language & Framework
- **Language**: Python 3.12
- **Deep Learning Framework**: PyTorch 2.9.0+
- **CUDA Version**: 12.6



## Future Work

- [ ] Train on complete dataset (131 volumes available)
- [ ] Implement 3D segmentation approaches (3D U-Net, V-Net, nnU-Net)
- [ ] Add advanced augmentations (elastic deformation, intensity variations)
- [ ] Explore ensemble methods combining multiple architectures
- [ ] Implement post-processing for boundary refinement
- [ ] Evaluate computational efficiency and inference speed
- [ ] Deploy as a web application for clinical use

---

## References
- [prathamgrover/3d-liver-segmentation](https://www.kaggle.com/datasets/prathamgrover/3d-liver-segmentation/code)
- [Medical Segmentation Decathlon](http://medicaldecathlon.com/)
- [Segmentation Models PyTorch (SMP)](https://github.com/qubvel/segmentation_models.pytorch)
- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [U-Net++: A Nested U-Net Architecture](https://arxiv.org/abs/1807.10165)
- [DeepLab: Semantic Image Segmentation](https://arxiv.org/abs/1606.00915)

---
