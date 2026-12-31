# ZS-IQA
This is the official repository of the paper 
## Foundation Models Boost Low-Level Perceptual Similarity Metrics

[Abhijay Ghildyal](https://abhijay9.github.io/), [Nabajeet Barman](https://www.linkedin.com/in/nabajeetbarman/), and [Saman Zadtootaghaj](https://www.linkedin.com/in/saman-zadtootaghaj-76947568/). 

In ICASSP, 2025. Please checkout the paper on [[Arxiv]](https://arxiv.org/abs/2409.07650)

![teaser](teaser.png?raw=true)

## Abstract

For full-reference image quality assessment (FR-IQA) using deep-learning approaches, the perceptual similarity score between a distorted image and a reference image is typically computed as a distance measure between features extracted from a pretrained CNN or more recently, a Transformer network. Often, these intermediate features require further fine-tuning or processing with additional neural network layers to align the final similarity scores with human judgments. So far, most IQA models based on foundation models have primarily relied on the final layer or the embedding for the quality score estimation. In contrast, this work explores the potential of utilizing the intermediate features of these foundation models, which have largely been unexplored so far in the design of low-level perceptual similarity metrics. We demonstrate that the intermediate features are comparatively more effective. Moreover, without requiring any training, these metrics can outperform both traditional and state-of-the-art learned metrics by utilizing distance measures between the features.

## Using the ZS-IQA Model

### With pyiqa

The DINOv1 and CLIP versions are also being added to [pyiqa](https://github.com/chaofengc/IQA-PyTorch) as `zs_iqa` and `zs_iqa-clip`.

### Install

Install [PyTorch](https://pytorch.org/get-started/locally/) for your system, then:

```
pip install -r requirements.txt
```

Both `transformers` 4 and 5 work. A GPU is recommended but not required.

### Score a pair of images

```
python run_single_img.py -m dinov1 -d l2 -ref <reference image> -dis <distorted image>
```

Lower scores mean more similar images. We recommend <b>dinov1</b>, the default.

- **Backbones** (`-m`): <b>dinov1</b>, <b>clip_vitb32</b>, <b>dinov2</b>, <b>clip_rn50</b>, <b>imagenet_vit</b> and more, see [models.py](models.py). Add the prefix `embed_` (for example <b>embed_dinov1</b>) to use the final embedding instead of the intermediate features.
- **Distances** (`-d`): L2 (<b>l2</b>), cosine (<b>cos</b>), symmetric KL divergence (<b>skld</b>), Jensen-Shannon divergence (<b>jsd</b>), Wasserstein distance (<b>wsd</b>) and sliced Wasserstein distance (<b>swd</b>). CNN backbones and embeddings support only l2 and cos.

### Run evaluation

Put the datasets in `data/live`, `data/tid2013` and `data/pipal`, set `ZSIQA_DATA` to the folder that contains them, or pass a dataset folder with `-root`. The expected files are those of the original releases:

- LIVE: `refimgs`, `jp2k`, `jpeg`, `wn`, `gblur`, `fastfading`, `dmos_realigned.mat` and `refnames_all.mat`
- TID2013: `reference_images`, `distorted_images` and `mos_with_names.txt`
- PIPAL (training set): `Train_Ref`, `Train_Dis` and `Train_Label`

```
python run.py -dat tid2013 -m dinov1 -d l2 -s dinov1_l2
python calc_scores.py -dat tid2013 -f dinov1_l2
```

This writes `results/tid2013_dinov1_l2.csv`, replacing the published file of the same name, and prints PLCC, SRCC and KRCC. Use `-sdir <folder>` in both commands to write elsewhere.

For the robustness tests, add `-rob <tra,sca,rot> -pct <strength>`.

The `deep_*` baselines need the `DeepDistanceMeasures` package from the repository in the acknowledgements. Set `DEEP_DISTANCE_MEASURES` to the folder that contains it.

### Tests

```
python -m pytest
```

## Citation

If you find this repository useful for your research, please cite the following paper.

```
@inproceedings{ghildyal2025zsiqa,
  title={Foundation Models Boost Low-Level Perceptual Similarity Metrics},
  author={Abhijay Ghildyal and Nabajeet Barman and Saman Zadtootaghaj},
  booktitle={IEEE International Conference on Acoustics, Speech and Signal Processing},
  year={2025}
}
```

## Acknowledgements
This repository borrows from [Deep-network-based-distribution-measures-for-full-reference-image-quality-assessment
](https://github.com/Buka-Xing/Deep-network-based-distribution-measures-for-full-reference-image-quality-assessment/tree/main). We thank the authors of these repositories for their incredible work and inspiration.
