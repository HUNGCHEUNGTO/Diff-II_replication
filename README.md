# Data augmentation: Diffusion models

This repository aims to explore how diffusion models can help data augmentation. It first replicates the result in Diff-II (CVPR 2025) and further optimize it. Possible directions are:

 - De-duplication reduces overfitting or memorization toward repeated or similar training samples.
 - Investigate optimal the range 𝛼 of spherical interpolation. Extrapolation tends to produce noisy samples. 
 - Optimizing how many synthetic images each class get
 - Replace circle interpolation to barycentric interpolation
 - Replace 2 stage denoising to suffixed denoising
 - Clean data before training

This is NOT a repository of Diff-II. 

# Set up the environemnt
Make sure your current directory is Diff-II_replication. 

pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple

**Performance of 5-shot**

| ResNet 5 shot | Aircraft | Cub | Car | Pet |
| :--- | :--- | :--- | :--- | :--- |
| Original | 36.06 (lr=0.1) | 51.17 (lr=0.1) | 40.1 (lr=0.1) | 86.35 (lr=0.01) |
| CutMix | 24.46 (lr=0.1) | 44.16 (lr=0.01) | 28.22 (lr=0.1) | 82.82 (pet, lr=0.01) |
| Mixup | 32.52 (lr=0.1, p=1) | 45.69 (lr=0.01, p=1) | 34.11 (lr=0.1, p=1) | 80.43 (lr=0.1, p=1) |
| Diff-II | 39.54 (lr=0.1) | 60.70 (lr=0.1) | 64.12 (lr=0.1) | 89.98 (lr=0.01) |

**5 shot Performance of ViT-B 16**

| Vit-b 5 shot | Aircraft | Cub | Car | Pet |
| :--- | :--- | :--- | :--- | :--- |
| Original | 33.09 (lr=10⁻³) | 73.27 (lr=0.1) | 59.72 (lr=10⁻³) | 91.35 (lr=10⁻³) |
| CutMix | 31.11 (lr=10⁻³, p=1) | 61.59 (lr=10⁻³) | 46.24 (lr=10⁻³) | 88.73 (lr=10⁻³) |
| Mixup | 35.37 (lr=10⁻³, p=1) | 73.44 (lr=10⁻³, p=1) | 58.12 (lr=10⁻³, p=1) | 90.14 (lr=10⁻³, p=1) |
| Diff-II | 40.44 (lr=10⁻³) | 78.55 (lr=0.1) | 76.83 (lr=10⁻³) | 94.22 (lr=10⁻³) |


# Inversion Circle Interpolation: Diffusion-based Image Augmentation for Data-scarce Classification (CVPR 2025)

**Diff-II is a novel and effective generative data augmentation method.**

![](teaser.jpg)


> [**Inversion Circle Interpolation: Diffusion-based Image Augmentation for Data-scarce Classification**](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_Inversion_Circle_Interpolation_Diffusion-based_Image_Augmentation_for_Data-scarce_Classification_CVPR_2025_paper.pdf)
> 
> Yanghao Wang, Long Chen               

# Updates
- (02/2025) Diff-II was accepted by CVPR 2025.
- (12/2024) Code is released.


# Get Start
## Environment
Create a conda environment and activate it with the following command:
```bash
conda env create -f environment.yaml
conda activate diff-ii
```
If this takes too long, `conda config --set solver libmamba` sets conda to use the `libmamba` solver and could speed up installation.

## Download datasets, learned concepts, and suffixes
This may take some time.
```bash
bash scripts/download.sh
```

## Run code
We implemented it on 8 x 3090Ti GPUs. Thus, you can adjust the number of GPUs by modifying the code's hyperparameters.
Depending on your needs, modify the scripts/run.sh file and run.
```bash
bash scripts/run.sh
```

# Citing Diff-II

If you use Diff-II in your research or wish to refer to the baseline results published here, please use the following BibTeX entry.

```BibTeX
@inproceedings{wang2025inversion,
  title={Inversion circle interpolation: Diffusion-based image augmentation for data-scarce classification},
  author={Wang, Yanghao and Chen, Long},
  booktitle={2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={25560--25569},
  year={2025},
  organization={IEEE}
}
```