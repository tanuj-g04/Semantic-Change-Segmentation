# Multi-Temporal Semantic Change Detection on DynamicEarthNet

Deep learning pipeline for pixel-level land cover segmentation and semantic change detection on multi-spectral satellite image time series. Developed as a research internship project at DRDO.

## Overview

Given a sequence of monthly satellite images of the same location, the pipeline predicts:

1. Dense pixel-level land cover class for each image (7 classes: Impervious, Agriculture, Forest, Wetlands, Soil, Water, Snow)
2. Where and what type of change occurred between consecutive months

Four architectures are implemented and compared through controlled ablation:

| Model | Encoder | Temporal Attention | Decoder | Params |
|-------|---------|--------------------|---------|--------|
| ResNet50 V1 | ResNet50 | Bottleneck only | U-Net | 45.2M |
| ResNet50 V2 | ResNet50 | Propagated to all scales | U-Net | 43.9M |
| SegFormer | MiT-B2 | Propagated to all scales | U-Net + upsamples | 27.5M |
| SegFormer++ | MiT-B2 | Propagated to all scales | UNet++ dense | 28.2M |

## Dataset

**DynamicEarthNet** — 75 globally distributed AOIs imaged monthly across 2018-2019 by Planet Labs' PlanetScope constellation at 3 metres per pixel in 4 spectral bands (Blue, Green, Red, NIR), with pixel-level annotations across 7 land cover classes.

Processed dataset is hosted publicly on HuggingFace:

```
https://huggingface.co/datasets/tanuj-04/dynamicearthnet-planet
```

Includes: Planet Fusion imagery (75 AOIs × 24 monthly time steps), processed single-band label maps, train/val/test splits, class weights, and trained model checkpoints.

## Results

Test set performance:

| Model | mIoU | SC | BC | SCS |
|-------|------|------|------|------|
| ResNet50 V1 | 0.3587 | 0.3544 | 0.0673 | 0.0673 |
| ResNet50 V2 | 0.4076 | 0.4021 | 0.0511 | 0.0511 |
| SegFormer | 0.4065 | 0.4021 | 0.0836 | 0.0836 |
| **SegFormer++** | **0.4142** | **0.4093** | 0.0822 | 0.0822 |

Best validation mIoU: 0.5128 (SegFormer++, epoch 30).

## Key Findings

- **Attention propagation to all decoder levels** (V1 → V2) was the single most impactful architectural change, improving mIoU by 14% while reducing parameters
- **Transformer encoders redistribute capability** rather than uniformly improving performance — helps complex spatial patterns, hurts rare classes
- **No model dominates on every class** — SegFormer++ is best on aggregate but V2 is better on Wetlands specifically
- **A data ceiling was hit** — all four architectures plateau at similar validation mIoU, indicating the 55-AOI training set (not model capacity) is the binding constraint
- **Change detection errors are block-level, not fine boundary jitter** — an explicit temporal consistency loss is the highest-priority next step

## Future Work

- Semi-supervised learning on the unused daily Planet Fusion archive (~30× training data increase)
- Satellite-specific pretrained encoders (SeCo, Prithvi) to reduce the ImageNet domain gap
- Explicit temporal consistency loss to directly optimise the BC change detection score
- Larger MiT variants or video-native architectures (Video Swin, TimeSformer) once the data ceiling is addressed

## Acknowledgements

Built on top of:

- **DynamicEarthNet** dataset — Toker et al., CVPR 2022
- **SitsSCD** architecture reference — Vincent et al., 2024
- **SegFormer / MiT-B2** — Xie et al., NeurIPS 2021
- **UNet++** — Zhou et al., 2018

Developed during a research internship at the Defence Research and Development Organisation (DRDO), India.
