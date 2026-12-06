# Face2Anime on Kaggle

`cycle gan.ipynb` contains the eleven assignment tasks. It runs only on a Kaggle
GPU; the Cloud machine prepares and submits the notebook. The original sample
outputs were cleared, so unexecuted cells cannot be mistaken for new results.

The only data source is the assignment's Google Drive file
`1Exc6QumR2r0aFUtfHOdAgle4F4I9zwF3`. There is no fallback dataset, external
photograph collection, pretrained generator, or pretrained feature extractor.
The ZIP is downloaded and checked on Kaggle, with a SHA-256 recorded in the
outputs. Hidden macOS metadata is excluded, and all four original splits are
preserved. The full audit checks image decoding, source dimensions, and
pixel-identical overlap between each domain's training and test splits.

Install the submission dependencies in your development environment:

```bash
python -m pip install kaggle==2.2.5 nbformat==5.11.1
```

Use the existing secure `KAGGLE_API_TOKEN` binding or official Kaggle credential
file. Credentials belong in environment settings, never in notebook cells,
metadata, Git, or command-line arguments. Network access must permit Kaggle's
API and output storage. The Kaggle run itself also needs Internet enabled to
download the exact Drive archive and install `gdown` if absent.

From this directory, prepare a submission without authenticating or running:

```bash
python submit_kaggle.py --prepare-only --owner YOUR_KAGGLE_USERNAME --profile smoke
```

Then submit an independent smoke run, inspect its logs, and submit full training:

```bash
python submit_kaggle.py --profile smoke
kaggle kernels status YOUR_KAGGLE_USERNAME/face2anime-cyclegan-smoke
python submit_kaggle.py --profile full
kaggle kernels status YOUR_KAGGLE_USERNAME/face2anime-cyclegan-full
```

The smoke profile performs eight training iterations using this same archive;
its images and losses are not final experimental evidence. Full training uses
the full training split for 40 planned epochs without per-epoch truncation. It
visits domain A once per epoch and samples domain B independently with replacement.
The settings are 128×128, batch size 1, accumulation
2, six residual blocks, Adam at 0.0002, cycle weight 10, and identity weight 5.
The rate remains constant for 20 epochs and then decays linearly. Automatic mixed
precision and a 50-image replay pool reduce cost and stabilize discriminators.
Only GPU 0 is used, even if Kaggle assigns more than one GPU. Budget and epoch
completion are recorded; a stopped schedule is reported as partial.

The training budget is nine hours per session. The notebook checkpoints complete
epochs, including optimizers, schedulers, replay pools, scaler, and RNG states.
To continue a partial full run, attach your previous output to a new kernel:

```bash
python submit_kaggle.py --profile full --slug face2anime-cyclegan-full-resume-2 \
  --resume-kernel YOUR_KAGGLE_USERNAME/face2anime-cyclegan-full
```

The resume path verifies the archive hash and full configuration before loading.
It rejects a different owner's checkpoint. Do not select a checkpoint using test
images; epoch previews use training images, and testA is used after training.

Download outputs to a directory outside the checkout:

```bash
kaggle kernels output YOUR_KAGGLE_USERNAME/face2anime-cyclegan-full \
  -p /workspace/.cycle-gan/downloaded-full
```

Inspect the executed notebook and `training_summary.json`, not just the process
status. Full-schedule completion, finite losses, image counts, generated images,
and saved checkpoint provenance must agree. Copy the full run's small JSON files,
figures, and ten comparison pairs into `results/`; retain large checkpoints and
all 898 generated test images in the versioned Kaggle output. Read all ten pairs
and fill `qualitative_review.csv`, the five discussion answers, and the final
report using those actual observations. Do not mark visual review complete from
loss values or from the smoke run. Input/output PSNR and SSIM are inappropriate
because no paired anime target exists.
