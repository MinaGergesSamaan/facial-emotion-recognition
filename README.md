# Facial emotion recognition

Neural Networks course team project at Ain Shams University (FCIS): classify faces into emotion classes, compared across several architectures.

| File | What it is |
|---|---|
| `convnext.py` | ConvNeXt V2 Tiny backbone (timm) with a CBAM attention block, MixUp, EMA weights, warm-up + cosine schedule and test-time augmentation |
| `maxvit.py` | MaxViT-T pretrained on ImageNet, with a custom head, face cropping, MixUp, label smoothing, warm-up LR, early stopping and test-time augmentation |
| `efficientnet_b3.py` | EfficientNet-B3 pretrained on ImageNet with CBAM attention, CutMix and MixUp, trained in two phases (frozen, then unfrozen backbone) |
| `transformer.py` | A small Vision Transformer built from PyTorch layers |
| `check.py` | Manual spot check of 20 random predictions |

## MaxViT result
**82.5% validation accuracy, 0.804 macro F1** on six classes (4,986 validation images, 15% stratified split).

Two Kaggle runs, which differ in how the best model was chosen:

| Run | Best model chosen by | Epoch kept | Accuracy | Macro F1 |
|---|---|---|---|---|
| [Run 1](results/maxvit_training_log.txt) | lowest validation loss | 27 of 35 | 81.7% | 0.794 |
| [Run 2](results/maxvit_training_log_f1_run.txt) | highest macro F1 | 45 of 50 | **82.5%** | **0.804** |

Per-class F1 for the model kept in run 2:

| disgust | happy | surprise | sad | angry | fear |
|---|---|---|---|---|---|
| 0.92 | 0.93 | 0.86 | 0.74 | 0.69 | 0.68 |

Angry, fear and sad are the weak classes, and most of their errors are confusions with each other. The same validation split was used to choose the model and to report these numbers, so they are optimistic and should not be read as accuracy on new data.

`maxvit.py` is the run 2 script. Run 1 was the same apart from selecting by validation loss.

## EfficientNet-B3 result
80.6% best validation accuracy (epoch 53 of 60), with the per-epoch history in [`results/efficientnet_b3_history.csv`](results/efficientnet_b3_history.csv). It used a 20% validation split and 300 px images, against 15% and 224 px for MaxViT, so the two numbers are not an exact like-for-like comparison.

## Kaggle test scores
Accuracy on the competition's hidden test set, which is much lower than on the validation split:

| Model | Validation | Private test | Public test |
|---|---|---|---|
| MaxViT-T (run 2) | 82.5% | 58.4% | 45.4% |
| EfficientNet-B3 | 80.6% | 55.9% | 44.6% |

The cause has not been confirmed. One thing to check is duplicate images: angry, disgust and fear have exactly the same number of validation images (675 each), which suggests those classes were filled up to equal size. Copies that land on both sides of a random split would inflate the validation score.

## Data
Not included. Put it under `data/` (`Training_data/<class>/`, `test/test/`, `reference.csv`).

```bash
pip install -r requirements.txt
python convnext.py
```
A CUDA GPU is expected.

## About this code
`maxvit.py` and `efficientnet_b3.py` are the Kaggle scripts with paths changed to `data/`. `convnext.py` and `transformer.py` were retyped from screenshots in the course portfolio, also with paths changed, and have not been run in full since.
