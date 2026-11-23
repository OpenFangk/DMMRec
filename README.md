# DMMRec

<p float="left"><img src="https://img.shields.io/badge/Python-v3.12.13-green"> <img src="https://img.shields.io/badge/PyTorch-v2.8.0-blue"> <br>

This is the PyTorch implementation for the paper:
>Fang Kai, Yu Zhang, Xinxing Yu, Hui Ma, Yiwen Zhang, and Yanyan Liang ["Towards Distribution Matching between Collaborative and Modality Spaces for Multimodal Recommendation"](https://doi.org/10.1145/3862868.3871233)

## Model Illustration

![DMMRec constructs collaborative, visual, and textual representations, separates popularity and individual components, and matches their distributions across the three spaces.](model-figure.png)

## Environment Setting

From the repository root, install the pinned dependencies in [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

## Examples

Download the preprocessed interactions and item features for [Baby, Sports, and Clothing](https://drive.google.com/drive/folders/13cBy1EA_saTUuXxVllKgtfci2A09jyaG?usp=sharing).

Place the files for each dataset under `data/<dataset>/` at the repository root. For Baby, the loader expects these paths.

```text
data/baby/
  baby.inter
  image_feat.npy
  text_feat.npy
```

For Sports and Clothing, use `data/sports/sports.inter` and `data/clothing/clothing.inter` with the same two feature filenames in each directory. The tab-separated interaction file must contain `userID`, `itemID`, and `x_label`. Split labels 0, 1, and 2 indicate training, validation, and test interactions, respectively. Row `i` in each feature array must correspond to item ID `i`.

## Examples to Run

From the repository root, choose the command for your dataset. Each command trains and evaluates DMMRec [model configuration](src/configs/model/dmmrec).

```bash
python src/main.py --model DMMRec --dataset baby
python src/main.py --model DMMRec --dataset sports
python src/main.py --model DMMRec --dataset clothing
```

## Acknowledgments

DMMRec builds on the data loading, training, and evaluation code from [MMRec](https://github.com/enoche/MMRec).

## Citation

If you use DMMRec in your research, please cite the paper.

```bibtex

```
