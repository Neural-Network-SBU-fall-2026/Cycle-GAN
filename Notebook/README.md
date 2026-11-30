# CycleGAN notebook

Open [cycle gan.ipynb](cycle%20gan.ipynb) with Python 3.11 or newer and install PyTorch, torchvision, Pillow, NumPy, Matplotlib, and gdown in the kernel environment.

- The saved run uses the alternate archive from Tri Le's project and trains a compact CycleGAN on CPU. The notebook verifies the downloaded ZIP by SHA-256.
- To use the assigned AniGAN Face2Anime archive, set `CYCLEGAN_PROFILE=face2anime` before starting the kernel or change the profile in the first code cell. If the environment cannot download from Google Drive, put the original ZIP beside the notebook as `face2anime.zip` or set `CYCLEGAN_ARCHIVE` to its path.
- `CYCLEGAN_WORK` selects the directory for extracted data, trained weights, and figures. It defaults to `cyclegan_work/`. The two profiles use different output locations.
- `CYCLEGAN_ACCUM_STEPS` raises the effective batch size without increasing the batch passed to the networks. The default is one.

The [report](../Latex/Sajjad_Ranjbar_Yazdi_405522012.pdf) documents the saved run and contains the theory answers.
