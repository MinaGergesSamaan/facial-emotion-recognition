# Facial emotion recognition

Neural Networks course team project at Ain Shams University (FCIS): classify faces into emotion classes, compared across several architectures.

| File | What it is |
|---|---|
| `convnext.py` | ConvNeXt V2 Tiny backbone (timm) with a CBAM attention block, MixUp, EMA weights, warm-up + cosine schedule and test-time augmentation |
| `transformer.py` | A small Vision Transformer built from PyTorch layers |
| `check.py` | Manual spot check of 20 random predictions |

## Data
Not included. Put it under `data/` (`Training_data/<class>/`, `test/test/`, `reference.csv`).

```bash
pip install -r requirements.txt
python convnext.py
```
A CUDA GPU is expected.

## About this code
`convnext.py` and `transformer.py` were retyped from screenshots in the course portfolio, with local paths changed to `data/`. They have not been run since. Known issue in `transformer.py`: `PatchEmbedding` takes three arguments but is called with four (`img_size` is extra), so it fails when the model is built.
