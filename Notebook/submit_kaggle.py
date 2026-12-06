"""Package the notebook and its two adjacent modules for a private Kaggle run."""
import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
import urllib.error
import urllib.request

import nbformat

MODULES = ('cyclegan.py', 'distribution_metric.py')


def prepare(owner, profile, directory, slug=None, resume_kernel=None, epochs=1, input_dataset=None, device='auto'):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', owner):
        raise ValueError('Invalid Kaggle owner')
    slug = slug or f'face2anime-cyclegan-{profile}'
    if not re.fullmatch(r'[a-z0-9-]+', slug) or epochs < 1:
        raise ValueError('Use a lowercase kernel slug and a positive epoch count')
    if resume_kernel and (not re.fullmatch(r'[A-Za-z0-9_-]+/[a-z0-9-]+', resume_kernel)
                          or resume_kernel.split('/')[0] != owner
                          or resume_kernel == f'{owner}/{slug}'):
        raise ValueError('Resume your own earlier kernel into a new kernel slug')
    if input_dataset and (not re.fullmatch(r'[A-Za-z0-9_-]+/[a-z0-9-]+(?:/[1-9][0-9]*)?',input_dataset)
                          or input_dataset.split('/')[0] != owner):
        raise ValueError('Use your own private input containing the verified original archive')
    folder = Path(__file__).parent
    source = folder/'cycle gan.ipynb'
    notebook = nbformat.read(source, as_version=4)
    files = {name:(folder/name).read_text() for name in MODULES}
    manifest = {name:hashlib.sha256(text.encode()).hexdigest() for name,text in files.items()}
    manifest['source_notebook_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    for cell in notebook.cells:
        tags = cell.metadata.get('tags', [])
        if cell.cell_type == 'code':
            cell.outputs, cell.execution_count = [], None
            cell.metadata.pop('execution_origin', None)
        if 'task-1' in tags:
            cell.source, count = re.subn(r'''^PROFILE = ["'](?:full|smoke)["']''',
                                         f'PROFILE = {profile!r}',cell.source,flags=re.MULTILINE)
            assert count == 1
            cell.source, count = re.subn(r'''^DEVICE_MODE = ["'](?:auto|cpu|cuda)["']''',
                                        f'DEVICE_MODE = {device!r}',cell.source,flags=re.MULTILINE)
            assert count == 1
            cell.source, count = re.subn(r'^EPOCHS = \d+',f'EPOCHS = {epochs}',cell.source,flags=re.MULTILINE)
            assert count == 1
        if 'reference-discussion' in tags:
            cell.source = ('## Qualitative evaluation\n\nInspect the ten newly generated pairs and record anime style, '
                'pose/expression, face details, artifacts, and diversity for each. Answer the five discussion '
                'questions using these outputs. The source reference review was removed from this new run '
                'so it cannot be confused with new observations.')
        if 'intro' in tags:
            cell.source = cell.source.split('**Reference execution.**')[0].rstrip()
    bootstrap = f'''import hashlib, importlib.util, json, os, subprocess, sys
from pathlib import Path
module_dir = Path("/kaggle/working/cyclegan-code")
module_dir.mkdir(parents=True, exist_ok=True)
files = json.loads({json.dumps(files)!r})
for name, source in files.items():
    (module_dir/name).write_text(source)
Path("/kaggle/working/source-manifest.json").write_text({json.dumps(manifest,indent=2)!r})
os.environ["CYCLEGAN_MODULE_DIR"] = str(module_dir)
os.environ["FACE2ANIME_WORK"] = "/kaggle/temp/face2anime"
os.environ["CYCLEGAN_OUTPUT"] = "/kaggle/working/output"
os.environ["CYCLEGAN_RESUME"] = {resume_kernel or ''!r}
offline = {bool(input_dataset)!r}
offline_root = None
def digest(path):
    with path.open("rb") as file: return hashlib.file_digest(file,"sha256").hexdigest()
if offline:
    manifests = list(Path("/kaggle/input").rglob("offline-provenance.json"))
    assert len(manifests) == 1, "Expected one verified original input"
    offline_root = manifests[0].parent
    provenance = json.loads(manifests[0].read_text())
    assert provenance["source_id"] == "1Exc6QumR2r0aFUtfHOdAgle4F4I9zwF3"
    assert provenance["archive_sha256"] == "8035d003919ae2d16d3b2c66796a114cc52ebf2e16dd12983e39c29937b9f6ed"
    assert digest(offline_root/provenance["archive_file"]) == provenance["archive_sha256"]
    assert provenance["weights_sha256"] == "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
    assert digest(offline_root/provenance["weights_file"]) == provenance["weights_sha256"]
    work = Path(os.environ["FACE2ANIME_WORK"]); work.mkdir(parents=True,exist_ok=True)
    archive_link = work/"face2anime.zip"
    if not archive_link.exists(): archive_link.symlink_to(offline_root/provenance["archive_file"])
    assert archive_link.resolve() == (offline_root/provenance["archive_file"]).resolve()
    cache = work/"kid-cache"; cache.mkdir(exist_ok=True)
    weight_link = cache/provenance["weights_file"]
    if not weight_link.exists(): weight_link.symlink_to(offline_root/provenance["weights_file"])
    assert weight_link.resolve() == (offline_root/provenance["weights_file"]).resolve()
requirements = [("pandas","pandas==2.3.3")]
if not offline: requirements.append(("gdown","gdown==6.5.2"))
if {profile!r} == "full": requirements.append(("torch_fidelity","torch-fidelity==0.3.0"))
for module, package in requirements:
    if importlib.util.find_spec(module) is None:
        if offline:
            wheels = list(offline_root.glob(module+"-*.whl"))
            assert len(wheels) == 1, "Required offline wheel is missing"
            assert digest(wheels[0]) == provenance["wheels"][wheels[0].name]
            if module == "torch_fidelity": assert digest(wheels[0]) == "d01284825595feb7dc3eae3dc9a0d8ced02be764813a3483f109bc142b52a1d3"
            subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps",str(wheels[0])],check=True)
        else:
            subprocess.run([sys.executable,"-m","pip","install",package],check=True)
'''
    notebook.cells.insert(0,nbformat.v4.new_code_cell(bootstrap,metadata={'tags':['kaggle-bundle']}))
    notebook.metadata['cyclegan'] = dict(profile=profile,epochs=epochs,execution_status='not_run',source_manifest=manifest)
    notebook.metadata.pop('reference_execution',None)
    nbformat.validate(notebook)
    directory.mkdir(parents=True,exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError('Submission directory must be empty')
    nbformat.write(notebook,directory/'cycle-gan.ipynb')
    metadata = dict(id=f'{owner}/{slug}',title=slug.replace('-', ' ').title(),code_file='cycle-gan.ipynb',
        language='python',kernel_type='notebook',is_private=True,enable_gpu=device!='cpu',enable_tpu=False,
        enable_internet=not bool(input_dataset),dataset_sources=[input_dataset] if input_dataset else [],competition_sources=[],model_sources=[],
        kernel_sources=[resume_kernel] if resume_kernel else [])
    (directory/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


def connect():
    # Test the normal managed route; do not bypass the environment's proxy policy.
    try:
        with urllib.request.urlopen('https://www.kaggle.com/api/v1/kernels/list',timeout=20):
            pass
    except urllib.error.HTTPError as error:
        if error.code not in (400,401,405):
            raise SystemExit(f'Kaggle returned HTTP {error.code}; authentication has not been verified') from None
    except urllib.error.URLError as error:
        raise SystemExit(f'Kaggle network connection failed: {error.reason}') from None
    os.environ.setdefault('KAGGLE_CONFIG_DIR','/workspace/.cycle-gan/kaggle')
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi(); api.authenticate()
    api.kernels_list(mine=True,page_size=1)
    return api


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=('smoke','full'),default='smoke')
    parser.add_argument('--epochs',type=int,default=1)
    parser.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    parser.add_argument('--input-dataset',help='Pinned private offline input, e.g. owner/slug/1; archive bytes remain unchanged')
    parser.add_argument('--timeout-seconds',type=int,help='Remote run limit; defaults to 1800 for smoke and 7200 for full')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--check',action='store_true',help='Test actual network and authenticated account access')
    parser.add_argument('--owner')
    parser.add_argument('--slug')
    parser.add_argument('--resume-kernel')
    parser.add_argument('--directory',type=Path)
    args=parser.parse_args()
    if args.timeout_seconds is not None and args.timeout_seconds < 1:
        parser.error('--timeout-seconds must be positive')
    if args.check:
        api=connect()
        print('Authenticated Kaggle access confirmed for',api.get_config_value('username'))
        return
    api=None; owner=args.owner
    if not args.prepare_only:
        api=connect(); authenticated=api.get_config_value('username')
        if owner and owner != authenticated:
            parser.error('Requested owner differs from the authenticated account')
        owner=authenticated
    if not owner:
        parser.error('--owner is required with --prepare-only')
    directory=args.directory or Path(tempfile.mkdtemp(prefix='cyclegan-kaggle-'))
    metadata=prepare(owner,args.profile,directory,args.slug,args.resume_kernel,args.epochs,args.input_dataset,args.device)
    print(f'Prepared private Kaggle run {metadata["id"]} in {directory}')
    if api is not None:
        timeout=args.timeout_seconds or (1800 if args.profile == 'smoke' else 7200)
        response=api.kernels_push(str(directory),timeout=str(timeout))
        if getattr(response,'error',None):
            raise RuntimeError(response.error)
        record=dict(ref=response.ref.strip('/').removeprefix('code/'),url=response.url,version=response.version_number,
                    profile=args.profile,epochs=args.epochs,timeout_seconds=timeout,device_request=args.device,
                    input_dataset=args.input_dataset)
        (directory/'submission.json').write_text(json.dumps(record,indent=2)+'\n')
        print(f'Submitted {response.url} (version {response.version_number})')
        print('Check the session status and validate the actual output files before accepting results.')


if __name__ == '__main__':
    main()
