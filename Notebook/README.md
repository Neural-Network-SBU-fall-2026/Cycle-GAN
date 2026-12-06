# Face2Anime on Kaggle

Open `cycle gan.ipynb`. It follows the supplied reference notebook: short task
cells import `cyclegan.py`, inspect all four published splits, train two generators
and discriminators, show ten held-out pairs, and compute the KID baseline and
translation comparison with `distribution_metric.py`.

The saved figures and tables are from the notebook supplied by the user. Their
origin is recorded in notebook metadata and `Reports/reference-provenance.json`.
The associated checkpoint and complete run output were not supplied, so these
results have not been independently reproduced. A new Kaggle submission removes
the reference outputs and its visual review. It does not relabel them as new results.

The user-added `cycle gan_sub.ipynb` is retained as an older alternate copy; the
submission helper uses `cycle gan.ipynb`.

## Data and experiment

The only image dataset is Drive file `1Exc6QumR2r0aFUtfHOdAgle4F4I9zwF3`.
There is no fallback archive or re-splitting. The archive's SHA-256, image-content
fingerprint, decoding failures, dimensions, modes, and byte/pixel train-test
overlap are checked. Duplicates within training are counted and retained.
The original archive downloaded through the official Drive endpoint is pinned
to SHA-256 `8035d003919ae2d16d3b2c66796a114cc52ebf2e16dd12983e39c29937b9f6ed`.

The full profile defaults to one complete epoch, width 32, six residual blocks,
batch 1, accumulation 1, 128×128 crops, seed 42, Adam at 0.0002 with betas
(0.5, 0.999), cycle weight 10, identity weight 5, and a 50-image replay pool.
Both domains are independently shuffled and every image is visited once per
epoch. `--epochs` requests a longer run. The smoke profile uses eight batches
and omits KID; it is not final model evidence.

KID uses the supplied `torch-fidelity` compatible Inception extractor and an
unscaled cubic-kernel MMD² estimate. Its fixed pretrained weights are used only
for evaluation. GAN weights start randomly, and all training and evaluation
images come from the specified Face2Anime archive. The feature-weight hash and
cached image-content hash are verified. The reported subset standard deviation
is variability over subsamples, not a confidence interval.

## Connection and submission

Use the secure `KAGGLE_API_TOKEN` environment binding or an existing official
Kaggle credential file. Never put tokens in source files or notebook metadata.
From the activated development environment:

```bash
cd Notebook
python submit_kaggle.py --check
python submit_kaggle.py --profile smoke
kaggle kernels status YOUR_USERNAME/face2anime-cyclegan-smoke
python submit_kaggle.py --profile full
kaggle kernels status YOUR_USERNAME/face2anime-cyclegan-full
```

Inspect the smoke logs before starting the full run. `--check` makes an actual
network request and authenticated account read. A staged notebook, a token name,
or a saved environment draft is not proof of connection.

To inspect packaging without authentication or GPU execution:

```bash
python submit_kaggle.py --prepare-only --owner YOUR_USERNAME --profile full
```

The helper embeds both adjacent Python modules, records their hashes, and requests
a private notebook. `--device auto` prefers CUDA if actually available; `--device
cuda` requires it, while `--device cpu` explicitly selects CPU on Kaggle. All
model training and evaluation remain on Kaggle, never on the local Cloud CPU.
The run record reports the observed device and thread count. Current runtime
probes found CPU-only PyTorch and no NVIDIA devices despite GPU requests.

The first online smoke run failed because external DNS did not work inside the
Kaggle runtime. A verified offline input avoids package and data downloads there:

```bash
python prepare_offline_input.py
python prepare_offline_input.py --upload
python submit_kaggle.py --profile smoke --device cpu \
  --input-dataset YOUR_USERNAME/sbu-face2anime-offline-input/1
```

The preparation command transfers the exact original ZIP bytes and the official
evaluation wheel/weights; it does not preprocess images or train a local model.
The private `.bin` file is the unchanged ZIP, with a pinned hash. The archive,
wheel, and weights are verified again on Kaggle. Offline mode uses no Internet
inside the run. Upload requires `www.googleapis.com`; output download requires
`www.kaggleusercontent.com`, in addition to the API hosts. Both domain additions
are saved in the environment draft and await runtime application.

After the smoke run passes, use its recorded training time to choose a suitable
full-run timeout, then run `--profile full` with the same pinned input. A remote
limit can be set using `--timeout-seconds`; the defaults are 30 minutes for smoke
and two hours for full. A longer CPU experiment needs a measured budget. Model
training is not marked complete from a successful connection or submitted job.

Complete-epoch checkpoints include networks, optimizers, mixed-precision scaler,
replay pools, RNG states, settings, and dataset provenance. To resume the same
planned experiment from your earlier output, use a new kernel slug:

```bash
python submit_kaggle.py --profile full --epochs 20 --slug face2anime-resume-2 \
  --resume-kernel YOUR_USERNAME/earlier-20-epoch-run
```

## Verify the new output

```bash
kaggle kernels output YOUR_USERNAME/face2anime-cyclegan-full -p /workspace/.cycle-gan/downloaded
python verify_artifacts.py /workspace/.cycle-gan/downloaded/output
```

The check requires matching archive, image-content, checkpoint and KID hashes,
complete batch counts, finite losses, ten distinct held-out names, and the saved
figures. Inspect the executed cells and actual comparisons as well. A new visual
review must describe the new model; old descriptions and reference KID values
are never carried into a fresh Kaggle execution.
