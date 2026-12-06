# CycleGAN: real faces to anime

The assignment implementation is in [Notebook/cycle gan.ipynb](Notebook/cycle%20gan.ipynb).
It uses only the exact Face2Anime Google Drive archive linked in the assignment,
keeps its original train/test splits, and runs training and inference on a Kaggle
runtime. No alternative image dataset or pretrained generator is used.

The main notebook now follows the readable execution supplied by the user and
imports the supplied training and distribution-metric modules. Its saved figures,
tables, and visual observations retain that reference provenance. A fresh Kaggle
submission clears those outputs and packages the actual adjacent modules.

**Kaggle access is verified** for the authenticated account. The first smoke run
failed before training because its runtime could not resolve PyPI. Two runtime
probes reported CPU-only PyTorch and no NVIDIA devices despite GPU requests.
Training therefore remains on Kaggle, with the actual available device recorded.

The exact original archive and verified evaluation dependencies are prepared as
an offline input. Upload and result download currently need the saved network
additions for `www.googleapis.com` and `www.kaggleusercontent.com` applied. No
new full training result is claimed. See [execution evidence](Notebook/kaggle-execution-status.json).

- [Kaggle submission, smoke check, full training, and resume](Notebook/README.md)
- [Report and separate theory source/build](Latex/README.md)
- [Project report, theory answers, and reference provenance](Reports/README.md)

The report uses the page design from the earlier `Auto-encoder` repository.
The project report analyses the supplied reference execution. The theory answers
are a separate PDF. Neither document claims a newly executed Kaggle result.
