"""Reproducible Face2Anime data preparation, CycleGAN training, and evaluation."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image

DATASET_ID = "1Exc6QumR2r0aFUtfHOdAgle4F4I9zwF3"
ARCHIVE_SHA256 = "8035d003919ae2d16d3b2c66796a114cc52ebf2e16dd12983e39c29937b9f6ed"
DATASET_URL = f"https://drive.google.com/uc?id={DATASET_ID}"
SPLITS = ("trainA", "trainB", "testA", "testB")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_files(root, split):
    return sorted(p for p in (Path(root) / split).rglob("*") if p.is_file()
                  and not p.name.startswith(".") and p.suffix.lower() in EXTENSIONS)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dataset_provenance(data):
    path = Path(data) / "provenance.json"
    if not path.is_file():
        raise ValueError("Dataset provenance is missing; prepare the original archive in a fresh cache")
    record = json.loads(path.read_text())
    if record.get("source_id") != DATASET_ID or record.get("archive_sha256") != ARCHIVE_SHA256:
        raise ValueError("This cache is not identified as the assignment's original archive")
    return record


def prepare_data(work):
    """Extract only split images, normalizing directory case and rejecting unsafe paths."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    data = work / "face2anime_cyclegan"
    # The paper reports 8,000 per training domain. Its public ZIP has 7,000.
    valid_counts = ((7000, 7000, 898, 898), (8000, 8000, 898, 898))
    if tuple(len(image_files(data, split)) for split in SPLITS) in valid_counts:
        record = dataset_provenance(data)
        archive = work / "face2anime.zip"
        if archive.exists() and sha256_file(archive) != record["archive_sha256"]:
            raise ValueError("The cached archive changed; choose a fresh cache")
        return data
    archive = work / "face2anime.zip"
    if not archive.is_file():
        try:
            import gdown
        except ModuleNotFoundError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
            import gdown
        pending = archive.with_suffix(".download")
        if not gdown.download(DATASET_URL, str(pending), quiet=False):
            raise RuntimeError("Could not download the official Face2Anime archive")
        if not zipfile.is_zipfile(pending):
            raise ValueError("The exact source returned a non-ZIP file")
        pending.replace(archive)
    provenance = dict(source_id=DATASET_ID, source_url=DATASET_URL,
                      archive_sha256=sha256_file(archive), archive_bytes=archive.stat().st_size)
    if provenance["archive_sha256"] != ARCHIVE_SHA256:
        raise ValueError("Downloaded bytes differ from the verified assignment archive")
    canonical = {split.lower(): split for split in SPLITS}
    if data.exists():
        raise ValueError(f"Existing split directory is incomplete: {data}")
    with tempfile.TemporaryDirectory(prefix="face2anime-extract-", dir=work) as folder:
        temporary = Path(folder) / "data"
        seen = set()
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                parts = Path(member.filename).parts
                if member.is_dir() or Path(member.filename).suffix.lower() not in EXTENSIONS:
                    continue
                if Path(member.filename).is_absolute() or ".." in parts or "\\" in member.filename:
                    raise ValueError(f"Unsafe archive path: {member.filename}")
                split = next((canonical[p.lower()] for p in parts[:-1] if p.lower() in canonical), None)
                if not split or "__MACOSX" in parts or parts[-1].startswith("."):
                    continue
                dst = temporary / split / parts[-1]
                if dst in seen:
                    raise ValueError(f"Duplicate image destination: {dst.name}")
                seen.add(dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as src, dst.open("wb") as target:
                    shutil.copyfileobj(src, target)
        actual = tuple(len(image_files(temporary, split)) for split in SPLITS)
        if actual not in valid_counts:
            raise ValueError(f"Unexpected split counts in {SPLITS}: {actual}")
        (temporary / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        temporary.rename(data)
    return data


def inspect_data(data):
    """Decode every image and check byte- and pixel-identical train/test overlap."""
    summary, hashes, pixels = {}, {}, {}
    fingerprint = hashlib.sha256()
    for split in SPLITS:
        paths = image_files(data, split)
        dimensions, modes, failures = Counter(), Counter(), []
        hashes[split] = set()
        pixels[split] = set()
        for path in paths:
            try:
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).digest()
                hashes[split].add(digest)
                fingerprint.update(path.relative_to(data).as_posix().encode() + digest)
                with Image.open(path) as image:
                    image.load()
                    dimensions[f"{image.width}x{image.height}"] += 1
                    modes[image.mode] += 1
                    rgb = image.convert("RGB")
                    pixels[split].add(hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).digest())
            except (OSError, ValueError) as error:
                failures.append(f"{path.name}: {error}")
        summary[split] = dict(count=len(paths), dimensions=dict(dimensions), modes=dict(modes),
                              unreadable=failures, unique_files=len(hashes[split]), unique_pixels=len(pixels[split]))
    train, test = hashes["trainA"] | hashes["trainB"], hashes["testA"] | hashes["testB"]
    summary["exact_train_test_overlap"] = len(train & test)
    summary["pixel_train_test_overlap"] = len((pixels["trainA"] | pixels["trainB"]) &
                                             (pixels["testA"] | pixels["testB"]))
    summary["content_sha256"] = fingerprint.hexdigest()
    summary["provenance"] = dataset_provenance(data)
    return summary


def save_examples(data, output, seed):
    rng = random.Random(seed)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5), layout="constrained")
    for row, split in zip(axes, ("trainA", "trainB")):
        for axis, path in zip(row, rng.sample(image_files(data, split), 5)):
            with Image.open(path) as photo:
                axis.imshow(photo.convert("RGB"))
                axis.set_title(f"{split} · {photo.width}×{photo.height}", fontsize=9)
            axis.axis("off")
    fig.savefig(output / "training-domains.jpg", dpi=130)
    plt.close(fig)


def image_transform(size, training=False):
    spatial = [transforms.Resize(size + size // 8, antialias=True),
               transforms.RandomCrop(size), transforms.RandomHorizontalFlip()] if training else [
                   transforms.Resize((size, size), antialias=True)]
    return transforms.Compose([*spatial, transforms.ToTensor(),
                               transforms.Normalize((0.5,) * 3, (0.5,) * 3)])


class UnpairedImages(Dataset):
    """Visit each A once per epoch and independently shuffle the B images."""
    def __init__(self, data, size, seed):
        self.photos = image_files(data, "trainA")
        self.anime = image_files(data, "trainB")
        self.transform = image_transform(size, training=True)
        self.seed = seed

    def set_epoch(self, epoch):
        self.pairing = list(range(len(self.anime)))
        random.Random(self.seed + epoch).shuffle(self.pairing)

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, index):
        with Image.open(self.photos[index]) as photo, Image.open(self.anime[self.pairing[index % len(self.pairing)]]) as anime:
            return self.transform(photo.convert("RGB")), self.transform(anime.convert("RGB"))


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, image):
        return image + self.layers(image)


def generator(width=32, blocks=6):
    layers = [nn.ReflectionPad2d(3), nn.Conv2d(3, width, 7),
              nn.InstanceNorm2d(width), nn.ReLU(True)]
    channels = width
    for _ in range(2):
        layers.extend([nn.Conv2d(channels, channels * 2, 3, 2, 1),
                       nn.InstanceNorm2d(channels * 2), nn.ReLU(True)])
        channels *= 2
    layers.extend(ResidualBlock(channels) for _ in range(blocks))
    for _ in range(2):
        layers.extend([nn.ConvTranspose2d(channels, channels // 2, 3, 2, 1, output_padding=1),
                       nn.InstanceNorm2d(channels // 2), nn.ReLU(True)])
        channels //= 2
    layers.extend([nn.ReflectionPad2d(3), nn.Conv2d(width, 3, 7), nn.Tanh()])
    return nn.Sequential(*layers)


def discriminator(width=32):
    return nn.Sequential(
        nn.Conv2d(3, width, 4, 2, 1), nn.LeakyReLU(0.2, True),
        nn.Conv2d(width, 2 * width, 4, 2, 1), nn.InstanceNorm2d(2 * width), nn.LeakyReLU(0.2, True),
        nn.Conv2d(2 * width, 4 * width, 4, 2, 1), nn.InstanceNorm2d(4 * width), nn.LeakyReLU(0.2, True),
        nn.Conv2d(4 * width, 8 * width, 4, 1, 1), nn.InstanceNorm2d(8 * width), nn.LeakyReLU(0.2, True),
        nn.Conv2d(8 * width, 1, 4, 1, 1),
    )


def initialize(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0, 0.02)
        nn.init.zeros_(module.bias)


class ReplayPool:
    def __init__(self, size):
        self.size = size
        self.images = []

    def query(self, batch):
        result = []
        for image in batch.detach().split(1):
            if len(self.images) < self.size:
                self.images.append(image.clone())
            elif self.size and random.random() < 0.5:
                index = random.randrange(self.size)
                self.images[index], image = image.clone(), self.images[index]
            result.append(image)
        return torch.cat(result)


def adversarial(scores, real):
    target = torch.ones_like(scores) if real else torch.zeros_like(scores)
    return nn.functional.mse_loss(scores, target)


def tensor_image(tensor):
    return to_pil_image(((tensor.detach().cpu().float() + 1) / 2).clamp(0, 1))


def cpu_threads():
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    limit = Path("/sys/fs/cgroup/cpu.max")
    if limit.is_file():
        quota, period = limit.read_text().split()
        if quota != "max": cores = min(cores, max(1, int(quota) // int(period)))
    return max(1, min(4, cores))


@torch.inference_mode()
def compare(model, data, size, seed, output, count=10):
    model.eval()
    transform = image_transform(size)
    paths = random.Random(seed + 1).sample(image_files(data, "testA"), count)
    fig, axes = plt.subplots(4, 5, figsize=(11, 8.5), layout="constrained")
    device = next(model.parameters()).device
    for i, path in enumerate(paths):
        with Image.open(path) as photo:
            x = transform(ImageOps.exif_transpose(photo).convert("RGB"))
        result = model(x.unsqueeze(0).to(device))[0]
        row, col = 2 * (i // 5), i % 5
        for offset, image, label in ((0, x, f"{i + 1:02d} · Real"), (1, result, f"{i + 1:02d} · Generated")):
            axis = axes[row + offset, col]
            axis.imshow(tensor_image(image))
            axis.set_title(label, fontsize=9)
            axis.axis("off")
    fig.savefig(output, dpi=145)
    plt.close(fig)
    return [path.relative_to(data).as_posix() for path in paths]


def plot_history(rows, output):
    groups = [("g_ab", "g_ba"), ("d_a", "d_b"), ("cycle_a", "cycle_b"), ("identity_a", "identity_b")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for axis, keys in zip(axes.flat, groups):
        for key in keys:
            axis.plot([row["step"] for row in rows], [row[key] for row in rows], label=key)
        axis.set(xlabel="Training batch", ylabel="Mean unweighted loss")
        axis.legend()
        axis.grid(alpha=0.25)
    fig.savefig(output, dpi=145)
    plt.close(fig)


def train(data, output, args, device):
    if not Path("/kaggle/working").is_dir():
        raise RuntimeError("Submit training to Kaggle; local Cloud training is not this workflow")
    torch.set_num_threads(cpu_threads())
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    g_ab, g_ba = [generator(args.width, args.blocks).apply(initialize).to(device) for _ in range(2)]
    d_a, d_b = [discriminator(args.width).apply(initialize).to(device) for _ in range(2)]
    if cuda:
        for model in (g_ab, g_ba, d_a, d_b):
            model.to(memory_format=torch.channels_last)
        print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    optim_g = torch.optim.Adam(itertools.chain(g_ab.parameters(), g_ba.parameters()), lr=2e-4, betas=(0.5, 0.999))
    optim_d = torch.optim.Adam(itertools.chain(d_a.parameters(), d_b.parameters()), lr=2e-4, betas=(0.5, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    pool_a, pool_b = ReplayPool(args.pool), ReplayPool(args.pool)
    dataset = UnpairedImages(data, args.size, args.seed)
    if len(dataset.photos) != len(dataset.anime):
        raise ValueError("The published training domains must have equal image counts for a complete unpaired pass")
    history, totals = [], Counter()
    step, window_start = 0, 0
    completed_epochs, previous_seconds = 0, 0.0
    settings = {key: value for key, value in vars(args).items() if key not in {"work", "data", "out", "resume"}}
    provenance = dataset_provenance(data)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved["settings"] != settings or saved["provenance"] != provenance:
            raise ValueError("Resume settings or original archive differ")
        for model, state in zip((g_ab, g_ba, d_a, d_b), saved["models"]):
            model.load_state_dict(state)
        optim_g.load_state_dict(saved["optim_g"]); optim_d.load_state_dict(saved["optim_d"])
        scaler.load_state_dict(saved["scaler"])
        pool_a.images = [x.to(device) for x in saved["pool_a"]]
        pool_b.images = [x.to(device) for x in saved["pool_b"]]
        random.setstate(saved["python_rng"]); torch.set_rng_state(saved["torch_rng"])
        if cuda: torch.cuda.set_rng_state_all(saved["cuda_rng"])
        npstate = saved["numpy_rng"]
        np.random.set_state((npstate[0], np.array(npstate[1], dtype=np.uint32), *npstate[2:]))
        history, step = saved["history"], saved["steps"]
        completed_epochs, previous_seconds = saved["completed_epochs"], saved["training_seconds"]
        window_start = step
        del saved
    if cuda: torch.cuda.synchronize(device)
    start = time.monotonic()
    initial_step = step
    initial_weight = next(g_ab.parameters()).detach().clone()
    keys = ("g_ab", "g_ba", "d_a", "d_b", "cycle_a", "cycle_b", "identity_a", "identity_b")

    for epoch in range(completed_epochs + 1, args.epochs + 1):
        dataset.set_epoch(epoch)
        loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                            pin_memory=cuda, generator=torch.Generator().manual_seed(args.seed + epoch))
        epoch_steps = min(len(loader), args.max_steps_per_epoch or len(loader))
        for index, (a, b) in enumerate(itertools.islice(loader, epoch_steps), 1):
            group_start = (index - 1) // args.accumulate * args.accumulate
            group_size = min(args.accumulate, epoch_steps - group_start)
            if index == group_start + 1:
                optim_g.zero_grad(set_to_none=True)
                optim_d.zero_grad(set_to_none=True)
            a, b = a.to(device, non_blocking=cuda), b.to(device, non_blocking=cuda)
            if cuda:
                a, b = a.contiguous(memory_format=torch.channels_last), b.contiguous(memory_format=torch.channels_last)
            d_a.requires_grad_(False)
            d_b.requires_grad_(False)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cuda):
                fake_b, fake_a = g_ab(a), g_ba(b)
                g_adv_ab, g_adv_ba = adversarial(d_b(fake_b), True), adversarial(d_a(fake_a), True)
                cycle_a = nn.functional.l1_loss(g_ba(fake_b), a)
                cycle_b = nn.functional.l1_loss(g_ab(fake_a), b)
                identity_a = nn.functional.l1_loss(g_ba(a), a)
                identity_b = nn.functional.l1_loss(g_ab(b), b)
                loss_g = g_adv_ab + g_adv_ba + 10 * (cycle_a + cycle_b) + 5 * (identity_a + identity_b)
            if not torch.isfinite(loss_g):
                raise FloatingPointError(f"Nonfinite generator loss at epoch {epoch}, step {index}")
            scaler.scale(loss_g / group_size).backward()

            d_a.requires_grad_(True)
            d_b.requires_grad_(True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cuda):
                loss_da = (adversarial(d_a(a), True) + adversarial(d_a(pool_a.query(fake_a)), False)) / 2
                loss_db = (adversarial(d_b(b), True) + adversarial(d_b(pool_b.query(fake_b)), False)) / 2
            if not torch.isfinite(loss_da + loss_db):
                raise FloatingPointError(f"Nonfinite discriminator loss at epoch {epoch}, step {index}")
            scaler.scale((loss_da + loss_db) / group_size).backward()
            if index == group_start + group_size:
                scaler.step(optim_g)
                scaler.step(optim_d)
                scaler.update()

            values = torch.stack([x.detach().float() for x in (
                g_adv_ab, g_adv_ba, loss_da, loss_db, cycle_a, cycle_b, identity_a, identity_b
            )]).cpu().tolist()
            if not all(np.isfinite(values)):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {index}")
            totals.update(dict(zip(keys, values)))
            step += 1
            if step % args.log_every == 0 or index == epoch_steps:
                row = {"epoch": epoch, "step": step, "elapsed_s": round(previous_seconds + time.monotonic() - start, 1)}
                row.update({name: totals[name] / (step - window_start) for name in keys})
                history.append(row)
                print(json.dumps(row), flush=True)
                window_start = step
                totals.clear()

        if cuda: torch.cuda.synchronize(device)
        npstate = np.random.get_state()
        state = dict(models=[m.state_dict() for m in (g_ab, g_ba, d_a, d_b)],
                     optim_g=optim_g.state_dict(), optim_d=optim_d.state_dict(), scaler=scaler.state_dict(),
                     pool_a=[x.cpu() for x in pool_a.images], pool_b=[x.cpu() for x in pool_b.images],
                     python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if cuda else [],
                     numpy_rng=(npstate[0], npstate[1].tolist(), *npstate[2:]), history=history,
                     steps=step, completed_epochs=epoch, settings=settings, provenance=provenance,
                     training_seconds=previous_seconds + time.monotonic() - start)
        pending = output / "training-state.partial"
        torch.save(state, pending); pending.replace(output / "training-state.pt")
        with (output / "training-losses.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=history[0].keys())
            writer.writeheader(); writer.writerows(history)

    checkpoint = {"A_to_B": g_ab.state_dict(), "B_to_A": g_ba.state_dict(),
                  "size": args.size, "width": args.width, "blocks": args.blocks, "steps": step,
                  "provenance": provenance, "settings": settings, "completed_epochs": args.epochs}
    batches_per_epoch = (len(dataset) + args.batch - 1) // args.batch
    expected_steps = args.epochs * min(batches_per_epoch, args.max_steps_per_epoch or batches_per_epoch)
    if step != expected_steps:
        raise RuntimeError("The completed batch count does not match the requested full epochs")
    if step > initial_step and torch.equal(initial_weight, next(g_ab.parameters())):
        raise RuntimeError("No generator update changed the weights")
    if any(not torch.isfinite(p).all() for m in (g_ab, g_ba, d_a, d_b) for p in m.parameters()):
        raise FloatingPointError("Nonfinite weights in the final checkpoint")
    torch.save(checkpoint, output / "generators.pt")
    with (output / "training-losses.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, output / "training-losses.png")
    return step, round(previous_seconds + time.monotonic() - start, 1)


def evaluate_checkpoint(checkpoint, data, output, seed, device):
    weights = torch.load(checkpoint, map_location=device, weights_only=True)
    if "provenance" in weights and weights["provenance"] != dataset_provenance(data):
        raise ValueError("The checkpoint and original dataset archive differ")
    model = generator(weights["width"], weights["blocks"]).to(device)
    model.load_state_dict(weights["A_to_B"])
    names = compare(model, data, weights["size"], seed, output / "held-out-comparisons.jpg")
    return names, weights["steps"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("/kaggle/temp/face2anime"))
    parser.add_argument("--data", type=Path, help="Reuse an already extracted dataset")
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--resume", type=Path, help="Own matching training-state.pt from a previous Kaggle output")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--accumulate", type=int, default=1,
                        help="Average gradients across this many batches before each optimizer update")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pool", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0,
                        help="Use a positive value for a short test, or zero to train on the complete split")
    args = parser.parse_args()
    if not Path("/kaggle/working").is_dir():
        raise RuntimeError("Submit this experiment to Kaggle")
    if min(args.epochs, args.batch, args.accumulate, args.width, args.blocks, args.log_every) < 1:
        parser.error("epochs, batch, accumulate, width, blocks, and log-every must be positive")
    if args.size < 32 or args.size % 4:
        parser.error("size must be a multiple of four and at least 32")
    if min(args.workers, args.pool, args.max_steps_per_epoch) < 0:
        parser.error("workers, pool and max-steps-per-epoch must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This run requires an enabled Kaggle GPU accelerator")
    if args.device == "auto": args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "generators.pt").exists() and not args.resume:
        raise ValueError("A completed checkpoint already exists; choose a fresh output directory")
    data = args.data or prepare_data(args.work)
    summary = inspect_data(data)
    print(json.dumps(summary), flush=True)
    (args.out / "dataset-audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    for split in SPLITS:
        if not summary[split]["count"] or summary[split]["unreadable"]:
            raise ValueError(f"Empty or unreadable split: {split}")
    if summary["exact_train_test_overlap"] or summary["pixel_train_test_overlap"]:
        raise ValueError("Exact duplicate bytes or decoded RGB content cross train/test splits")
    (args.out / "dataset-provenance.json").write_text(json.dumps(summary["provenance"], indent=2) + "\n")
    save_examples(data, args.out, args.seed)
    steps, elapsed = train(data, args.out, args, device)
    test_paths, checkpoint_steps = evaluate_checkpoint(args.out / "generators.pt", data, args.out, args.seed, device)
    if checkpoint_steps != steps:
        raise RuntimeError("Checkpoint step count does not match the completed run")
    settings = {key: value for key, value in vars(args).items() if key not in {"work", "data", "out", "resume"}}
    run = dict(settings=settings, steps=steps, training_seconds=elapsed, test_paths=test_paths,
               torch_version=torch.__version__, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               learning_rate=2e-4, betas=[0.5, 0.999], cycle_weight=10, identity_weight=5,
               artifact_schema=2, dataset_provenance=summary["provenance"],
               execution_backend="kaggle",num_threads=torch.get_num_threads(),
               dataset_content_sha256=summary["content_sha256"],
               checkpoint_sha256=sha256_file(args.out / "generators.pt"),
               implementation_sha256=sha256_file(Path(__file__)))
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run), flush=True)


if __name__ == "__main__":
    main()
