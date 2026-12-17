# Facial emotion recognition

Neural Networks course team project at Ain Shams University (FCIS): classify faces into emotion classes, compared across several architectures.

| File | What it is |
|---|---|
| `convnext.py` | ConvNeXt V2 Tiny backbone (timm) with a CBAM attention block, MixUp, EMA weights, warm-up + cosine schedule and test-time augmentation |
| `maxvit.py` | MaxViT-T pretrained on ImageNet, with a custom head, face cropping, MixUp, label smoothing, warm-up LR, early stopping and test-time augmentation |
| `transformer.py` | A small Vision Transformer built from PyTorch layers |
| `check.py` | Manual spot check of 20 random predictions |

## MaxViT result
Six classes, 4,986 validation images (15% stratified split), from the Kaggle run in [`results/maxvit_training_log.txt`](results/maxvit_training_log.txt):

| Epoch | Validation accuracy | Note |
|---|---|---|
| 27 | 81.7% | lowest validation loss; these weights were saved |
| 35 | 82.5% | highest accuracy; training stopped early here |

## Data
Not included. Put it under `data/` (`Training_data/<class>/`, `test/test/`, `reference.csv`).

```bash
pip install -r requirements.txt
python convnext.py
```
A CUDA GPU is expected.

## About this code
`maxvit.py` is the Kaggle script with paths changed to `data/`. `convnext.py` and `transformer.py` were retyped from screenshots in the course portfolio, also with paths changed, and have not been run in full since.
