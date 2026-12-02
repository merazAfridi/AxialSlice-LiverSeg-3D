# Liver Segmentation in 3D CT (Axial Slices)

I segment the liver from 3D CT scans by cutting each volume into 2D axial slices and training 2D segmentation models on them. I compared 5 encoder-decoder models, all with ImageNet pretrained encoders from [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch).

## Data

- Medical Segmentation Decathlon, Task03 Liver ([Kaggle copy](https://www.kaggle.com/datasets/prathamgrover/3d-liver-segmentation))
- I used the first 50 volumes (sorted by name)
- Kept only the axial slices that have liver in them
- Tumour label merged into liver, so it's 2 classes (background, liver)
- Resized to 256x256, negative values clipped to 0, scaled to [0, 1]

## Split (by patient)

My first version split the 4,173 slices randomly (85/10/5). That was a mistake. Slices from the same patient ended up in both train and test, and neighbouring slices look almost the same, so the test score was too high.

Now I split by patient first and then cut the volumes into slices. There's no overlap between the sets.

| Split | Patients | Slices |
|-------|:--------:|:------:|
| Train | 40 | 3,238 |
| Val   | 5  | 504 |
| Test  | 5  | 431 |

Test patients: liver_102, liver_11, liver_117, liver_120, liver_122 (seed 42).

## Models

| Notebook | Model |
|----------|-------|
| `liver_unetpp_resnet101.ipynb` | U-Net++ + ResNet101 |
| `liver_unet_vgg19bn.ipynb` | U-Net + VGG19-BN |
| `liver_unetpp_effnetb0.ipynb` | U-Net++ + EfficientNet-B0 |
| `liver_deeplabv3p_resnet101.ipynb` | DeepLabV3+ + ResNet101 |
| `liver_deeplabv3p_convnextv2.ipynb` | DeepLabV3+ + ConvNeXtV2 Base |

## Training

The setup is the same for all models: cross-entropy loss, Adam (lr 3e-4, weight decay 1e-5), batch size 16, 10 epochs, one T4 GPU (Colab/Kaggle). I keep the epoch with the best val Dice and test that one.

## Results

Test Dice is averaged over the 431 test slices.

| Model | Test Loss | Test Dice | Old Dice (slice split) |
|-------|:---------:|:---------:|:----------------------:|
| U-Net++ + ResNet101 | 0.0121 | **0.888** | 0.943 |
| U-Net + VGG19-BN | 0.0104 | 0.884 | 0.938 |
| U-Net++ + EfficientNet-B0 | 0.0121 | 0.870 | 0.933 |
| DeepLabV3+ + ResNet101 | 0.0112 | 0.865 | 0.922 |
| DeepLabV3+ + ConvNeXtV2 | 0.0144 | 0.857 | 0.887 |

All 5 models dropped by about 0.03 to 0.06 after the fix. The old numbers were inflated by the leak. The new ones show how the models do on patients they have never seen.

## What I noticed

- U-Net++ ResNet101 and U-Net VGG19 came out on top, but they're very close. With only 5 test patients I wouldn't call either one a clear winner.
- Most mistakes are on the first and last slices of the liver, where there's only a tiny piece of it. The model often predicts nothing there, so Dice for those slices is close to 0, and that pulls the average down.
- Val Dice jumps around from epoch to epoch (DeepLabV3+ R101 fell to 0.58 at epoch 10). The val set is small and the lr is fixed, so this isn't surprising.
- I only test on slices that contain liver, so false positives on empty slices aren't measured.

## Next

- Use all 131 volumes
- Add Dice loss and an lr scheduler
- Report Dice per patient (3D), not only per slice
- Try a 3D model or nnU-Net
