"""Measure KID against held-out anime faces and a no-translation baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3, URL_INCEPTION_V3

from cyclegan import generator, image_files, image_transform, inspect_data, dataset_provenance, sha256_file, cpu_threads


def image_batches(paths, size, batch_size):
    transform = image_transform(size)
    for start in range(0, len(paths), batch_size):
        images = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as image:
                images.append(transform(ImageOps.exif_transpose(image).convert("RGB")))
        yield torch.stack(images)


@torch.inference_mode()
def extract_features(extractor, paths, size, batch_size, model=None):
    device = next(extractor.parameters()).device
    features = []
    for batch in image_batches(paths, size, batch_size):
        batch = batch.to(device)
        if model is not None:
            batch = model(batch)
        pixels = ((batch.float() + 1) * 127.5).clamp(0, 255).round().to(torch.uint8)
        features.append(extractor(pixels)[0].cpu())
    return torch.cat(features).numpy().astype(np.float64)


def kid(x, y, subsets=50, subset_size=100, seed=73):
    if (x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or
            not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("KID requires finite, matching feature matrices")
    if subsets < 2 or not 2 <= subset_size <= min(len(x), len(y)):
        raise ValueError("KID requires at least two valid subsets and enough images in each domain")
    def kernel(a, b):
        return (a @ b.T / a.shape[1] + 1) ** 3

    xx, yy, xy = kernel(x, x), kernel(y, y), kernel(x, y)

    def mmd(a, b, cross):
        def off_diagonal(k):
            n = len(k)
            return (k.sum() - k.trace()) / (n * (n - 1))
        return off_diagonal(a) + off_diagonal(b) - 2 * cross.mean()

    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(subsets):
        a = rng.choice(len(x), subset_size, replace=False)
        b = rng.choice(len(y), subset_size, replace=False)
        scores.append(mmd(xx[np.ix_(a, a)], yy[np.ix_(b, b)], xy[np.ix_(a, b)]))
    return dict(all_images=float(mmd(xx, yy, xy)), subset_mean=float(np.mean(scores)),
                subset_std=float(np.std(scores, ddof=1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.checkpoint and not args.out:
        parser.error("--out is required with --checkpoint")
    if not Path("/kaggle/working").is_dir():
        raise RuntimeError("Run distribution evaluation on Kaggle")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(cpu_threads())
    args.cache.mkdir(parents=True, exist_ok=True)
    state_path = args.cache / "weights-inception-2015-12-05-6726825d.pth"
    if not state_path.exists():
        torch.hub.download_url_to_file(URL_INCEPTION_V3, str(state_path), hash_prefix="6726825d")
    extractor_sha256 = sha256_file(state_path)
    if not extractor_sha256.startswith("6726825d"):
        raise ValueError("Cached Inception weights failed the published hash prefix")
    extractor = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"],
                                            feature_extractor_weights_path=str(state_path)).to(device).eval()
    weights = torch.load(args.checkpoint, weights_only=True, map_location=device) if args.checkpoint else None
    if weights and weights.get("provenance") != dataset_provenance(args.data):
        raise ValueError("The checkpoint and original Face2Anime archive differ")
    audit = inspect_data(args.data)
    if any(audit[s]["unreadable"] for s in ("trainA", "trainB", "testA", "testB")):
        raise ValueError("Dataset decoding failed before KID")
    if audit["exact_train_test_overlap"] or audit["pixel_train_test_overlap"]:
        raise ValueError("Train/test overlap must be resolved before KID")
    size = weights["size"] if weights else 128
    sources = image_files(args.data, "testA")
    targets = image_files(args.data, "testB")
    if len(sources) < 100 or len(targets) < 100:
        parser.error("KID requires at least 100 test images per domain")
    reference_path = args.cache / f"reference-{size}.npz"
    fingerprint_path = args.cache / f"reference-{size}.json"
    fingerprint = dict(content_sha256=audit["content_sha256"], extractor_sha256=extractor_sha256, size=size)
    source_names = [p.relative_to(args.data).as_posix() for p in sources]
    target_names = [p.relative_to(args.data).as_posix() for p in targets]
    if reference_path.exists():
        if not fingerprint_path.is_file() or json.loads(fingerprint_path.read_text()) != fingerprint:
            raise ValueError("Cached features have different or missing provenance; choose a fresh cache")
        with np.load(reference_path) as cached:
            if source_names != cached["source_names"].tolist() or target_names != cached["target_names"].tolist():
                raise ValueError(f"Cached split names differ. Choose a new cache directory: {args.cache}")
            source, target = cached["source"], cached["target"]
    else:
        source = extract_features(extractor, sources, size, args.batch)
        target = extract_features(extractor, targets, size, args.batch)
        np.savez(reference_path, source=source, target=target,
                 source_names=source_names, target_names=target_names)
        fingerprint_path.write_text(json.dumps(fingerprint, indent=2) + "\n")
    print(f"Reference features: {len(source)} photos, {len(target)} anime images", flush=True)
    if weights:
        model = generator(weights["width"], weights["blocks"]).to(device).eval()
        model.load_state_dict(weights["A_to_B"])
        translated = extract_features(extractor, sources, size, args.batch, model)
        result = dict(metric="KID (unscaled polynomial-kernel MMD²)",
                      extractor="torch-fidelity Inception v3 compatible pool3 (2048)",
                      image_size=size, samples_per_domain=[len(source), len(target)], subset_size=100,
                      subsets=50, subset_seed=73, checkpoint_steps=weights["steps"],
                      identity_vs_testB=kid(source, target), translated_vs_testB=kid(translated, target),
                      checkpoint_sha256=sha256_file(args.checkpoint),
                      dataset_content_sha256=audit["content_sha256"],
                      extractor_weights_sha256=extractor_sha256)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
