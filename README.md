# pdc-a2-fa23-bcs-117

CSC334 Assignment 2 — Food-101 classifier (PyTorch, ResNet-50), multi-GPU training on Kaggle (T4 x2), FastAPI serving in Docker, Jenkins retraining pipeline.

- Student: FA23-BCS-117
- Docker Hub: `<dockerhub-username>/fa23-bcs-117-food101`

## Layout
- `config/fa23-bcs-117.json` — personal split config (do not edit)
- `split.py` — Appendix A split script (unchanged)
- `data/` — data batches (`batch_*.csv`: `image_id,label`)
- `kaggle/` — `train.py`, `kernel-metadata.json`
- `app/` — FastAPI app (`GET /accuracy`, `POST /predict`)
- `Dockerfile`

## Split
```
python split.py config/fa23-bcs-117.json <food-101 dir with meta/ and images/> .
```
