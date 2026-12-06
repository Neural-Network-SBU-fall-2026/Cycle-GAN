# CycleGAN: real faces to anime

The assignment implementation is in [Notebook/cycle gan.ipynb](Notebook/cycle%20gan.ipynb).
It uses only the exact Face2Anime Google Drive archive linked in the assignment,
keeps its original train/test splits, and runs training and inference on a Kaggle
GPU. No alternative image dataset or pretrained generator is used.

The main notebook now follows the readable execution supplied by the user and
imports the supplied training and distribution-metric modules. Its saved figures,
tables, and visual observations retain that reference provenance. A fresh Kaggle
submission clears those outputs and packages the actual adjacent modules.

**New Kaggle execution remains blocked:** the running machine has no injected
Kaggle credential binding and its proxy currently rejects Kaggle with CONNECT
403. The required domains and secret binding have been saved as an environment
configuration draft, but have not been applied to the running machine.

- [Kaggle submission, smoke check, full training, and resume](Notebook/README.md)
- [Report and separate theory source/build](Latex/README.md)
- [Project report, theory answers, and reference provenance](Reports/README.md)

The report uses the page design from the earlier `Auto-encoder` repository.
The project report analyses the supplied reference execution. The theory answers
are a separate PDF. Neither document claims a newly executed Kaggle result.
