"""Prepare or submit a private, GPU-enabled Kaggle run without copying credentials."""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import nbformat


def prepare(owner, profile, directory, slug=None, resume_kernel=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", owner):
        raise ValueError("Invalid Kaggle owner")
    slug = slug or f"face2anime-cyclegan-{profile}"
    if not re.fullmatch(r"[a-z0-9-]+", slug):
        raise ValueError("Use a lowercase Kaggle kernel slug")
    if resume_kernel:
        if not re.fullmatch(r"[A-Za-z0-9_-]+/[a-z0-9-]+", resume_kernel):
            raise ValueError("Resume source must be owner/kernel-slug")
        if resume_kernel.split('/')[0] != owner or resume_kernel == f"{owner}/{slug}":
            raise ValueError("Resume from your own previous kernel into a new kernel slug")
    source = Path(__file__).with_name('cycle gan.ipynb')
    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        cell.outputs, cell.execution_count = [], None
        if 'task-1' in cell.metadata.get('tags', []):
            cell.source, count = re.subn(r'''^PROFILE = ["'](?:full|smoke)["']''',
                f'PROFILE = {profile!r}', cell.source, flags=re.MULTILINE)
            assert count == 1, 'Expected one profile parameter in task 1'
        if resume_kernel and 'task-6' in cell.metadata.get('tags', []):
            assert cell.source.count('RESUME_FROM = None') == 1
            cell.source = cell.source.replace('RESUME_FROM = None',
                'resume_candidates = list(Path("/kaggle/input").rglob("latest.pt"))\n'
                'assert len(resume_candidates) == 1, "Expected one own resume checkpoint."\n'
                'RESUME_FROM = resume_candidates[0]', 1)
    notebook.metadata['cyclegan'].update(profile=profile, execution_status='not_run')
    nbformat.validate(notebook)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError('Submission directory must be empty; existing files are preserved')
    nbformat.write(notebook, directory/'cycle-gan.ipynb')
    metadata = dict(id=f'{owner}/{slug}', title=f'Face2Anime CycleGAN {profile}',
        code_file='cycle-gan.ipynb', language='python', kernel_type='notebook',
        is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
        dataset_sources=[], competition_sources=[], model_sources=[],
        kernel_sources=[resume_kernel] if resume_kernel else [])
    (directory/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('smoke','full'), default='smoke')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--owner', help='Needed for prepare-only; inferred from authentication on submission')
    parser.add_argument('--slug', help='A new slug is required when resuming an earlier run')
    parser.add_argument('--resume-kernel', help='Your own earlier owner/kernel-slug with latest.pt output')
    parser.add_argument('--directory', type=Path, help='New, empty staging directory outside the checkout')
    args = parser.parse_args()
    api = None
    owner = args.owner
    if not args.prepare_only:
        os.environ.setdefault('KAGGLE_CONFIG_DIR', '/workspace/.cycle-gan/kaggle')
        # Official Kaggle authentication reads existing environment/file bindings.
        # No token argument, token logging, login flow, or credential copy is used.
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        authenticated_owner = api.get_config_value('username')
        if owner and owner != authenticated_owner:
            parser.error('Requested owner differs from the authenticated account')
        owner = authenticated_owner
    if not owner:
        parser.error('--owner is required with --prepare-only')
    directory = args.directory or Path(tempfile.mkdtemp(prefix='cyclegan-kaggle-'))
    metadata = prepare(owner, args.profile, directory, args.slug, args.resume_kernel)
    print(f'Prepared private GPU run {metadata["id"]} in {directory}')
    if api is not None:
        response = api.kernels_push(str(directory), timeout='39600')
        error = getattr(response, 'error', None)
        if error:
            raise RuntimeError(error)
        print(f'Submitted https://www.kaggle.com/code/{metadata["id"]}')
        print('Submission is not proof of success; check kernels status, logs, and outputs.')


if __name__ == '__main__':
    main()
