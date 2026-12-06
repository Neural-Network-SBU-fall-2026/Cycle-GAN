"""Verify the original archive and evaluation dependencies for a private Kaggle input."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.parse import urlparse
import urllib.request
import urllib.error
import zipfile

import requests

SOURCE_ID = '1Exc6QumR2r0aFUtfHOdAgle4F4I9zwF3'
ARCHIVE_SHA256 = '8035d003919ae2d16d3b2c66796a114cc52ebf2e16dd12983e39c29937b9f6ed'
WHEEL = 'torch_fidelity-0.3.0-py3-none-any.whl'
WHEEL_SHA256 = 'd01284825595feb7dc3eae3dc9a0d8ced02be764813a3483f109bc142b52a1d3'
WEIGHTS = 'weights-inception-2015-12-05-6726825d.pth'
WEIGHTS_SHA256 = '6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2'
WEIGHTS_URL = 'https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/'+WEIGHTS


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def obtain(url,path,expected,params=None):
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f'Existing {path.name} has an unexpected hash; it was preserved')
        return
    pending=path.with_suffix(path.suffix+'.partial')
    try:
        with requests.get(url,params=params,stream=True,timeout=60) as response:
            response.raise_for_status()
            length=int(response.headers.get('Content-Length',0)); written=0; reported=0
            with pending.open('wb') as file:
                for block in response.iter_content(4*1024*1024):
                    file.write(block);written+=len(block)
                    if written-reported >=128*1024*1024:
                        print(path.name,written,'bytes',flush=True);reported=written
            if length and length != written:
                raise ValueError('Content-Length mismatch')
    except requests.RequestException as error:
        raise RuntimeError(f'Download failed for {path.name}: {type(error).__name__}') from None
    if digest(pending) != expected:
        raise ValueError(f'{path.name} failed its recorded source hash')
    pending.replace(path)


def prepare(directory):
    directory.mkdir(parents=True,exist_ok=True)
    archive=directory/'face2anime-archive.bin'
    obtain('https://drive.usercontent.google.com/download',archive,ARCHIVE_SHA256,
           {'id':SOURCE_ID,'export':'download','confirm':'t'})
    if not zipfile.is_zipfile(archive):
        raise ValueError('The original archive is not a ZIP')
    wheel=directory/WHEEL
    if not wheel.exists():
        cached=directory/'packages'/WHEEL
        if cached.exists() and digest(cached)==WHEEL_SHA256:
            shutil.copyfile(cached,wheel)
        else:
            response=requests.get('https://pypi.org/pypi/torch-fidelity/0.3.0/json',timeout=30)
            response.raise_for_status()
            item=next(f for f in response.json()['urls'] if f['filename']==WHEEL)
            if item['digests']['sha256'] != WHEEL_SHA256:
                raise ValueError('The official PyPI wheel hash changed')
            obtain(item['url'],wheel,WHEEL_SHA256)
    if digest(wheel) != WHEEL_SHA256:
        raise ValueError('The offline wheel hash differs')
    obtain(WEIGHTS_URL,directory/WEIGHTS,WEIGHTS_SHA256)
    manifest=dict(source_id=SOURCE_ID,source_url='https://drive.google.com/uc?id='+SOURCE_ID,
        acquisition_url='https://drive.usercontent.google.com/download',archive_file=archive.name,
        archive_sha256=ARCHIVE_SHA256,archive_bytes=archive.stat().st_size,
        wheels={WHEEL:WHEEL_SHA256},weights_file=WEIGHTS,weights_sha256=WEIGHTS_SHA256)
    (directory/'offline-provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def upload(directory):
    # Fail before the SDK starts repeated retries if the upload destination is blocked.
    try:
        with urllib.request.urlopen('https://www.googleapis.com/',timeout=20):
            pass
    except urllib.error.HTTPError:
        pass  # An HTTP response establishes that the managed route reached this service.
    except urllib.error.URLError:
        raise RuntimeError('The upload route to www.googleapis.com is blocked; apply the saved network addition') from None
    from kaggle.api.kaggle_api_extended import KaggleApi, ResumableUploadResult

    class BoundedUploadApi(KaggleApi):
        def upload_complete(self,path,url,quiet,resume=False):
            """Use GCS resumable chunks and bounded requests without logging signed URLs."""
            size=Path(path).stat().st_size
            session=requests.Session()
            try:
                response=session.put(url,headers={'Content-Length':'0','Content-Range':f'bytes */{size}'},timeout=(10,60))
                if response.status_code in (200,201):
                    return ResumableUploadResult.COMPLETE
                if response.status_code==404:
                    return ResumableUploadResult.EXPIRED
                if response.status_code!=308:
                    raise RuntimeError(f'Upload status request returned HTTP {response.status_code}')
                offset=int(response.headers.get('Range','bytes=0--1').split('-')[-1])+1 if response.headers.get('Range') else 0
                with Path(path).open('rb') as file:
                    file.seek(offset)
                    while offset<size:
                        block=file.read(4*1024*1024)
                        response=session.put(url,data=block,headers={'Content-Length':str(len(block)),
                            'Content-Range':f'bytes {offset}-{offset+len(block)-1}/{size}'},timeout=(10,60))
                        if response.status_code in (200,201):
                            if offset+len(block)!=size:
                                raise RuntimeError('Upload completed before the declared byte count')
                            print('Uploaded',Path(path).name,size,'bytes',flush=True)
                            return ResumableUploadResult.COMPLETE
                        if response.status_code in (500,502,503,504):
                            return ResumableUploadResult.INCOMPLETE
                        if response.status_code!=308:
                            raise RuntimeError(f'Upload chunk returned HTTP {response.status_code}')
                        end=int(response.headers['Range'].split('-')[-1])+1
                        if end!=offset+len(block):
                            raise RuntimeError('Upload byte range did not advance as expected')
                        offset=end
                return ResumableUploadResult.INCOMPLETE
            except requests.RequestException as error:
                raise RuntimeError(f'Upload transport failed for {urlparse(url).hostname}: {type(error).__name__}') from None

    api=BoundedUploadApi();api.authenticate()
    owner=api.get_config_value('username')
    metadata=dict(id=owner+'/sbu-face2anime-offline-input',title='Sbu Face2Anime Offline Input',
        licenses=[{'name':'other'}],description='Private coursework input. Unchanged bytes of the assignment Face2Anime archive, '
        'verified PyPI torch-fidelity wheel and official Inception evaluation weights. No alternative images. Original licenses apply.')
    (directory/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    result=api.dataset_create_new(str(directory),public=False,quiet=True,convert_to_csv=False,dir_mode='skip',
        ignore_patterns=['*.partial','creation-result.json','packages/'])
    if result.error:
        raise RuntimeError(result.error)
    print('Private input:',result,flush=True)
    (directory.parent/'face2anime-input-creation.json').write_text(str(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('/workspace/.cycle-gan/offline-input'))
    parser.add_argument('--upload',action='store_true',help='Upload the verified files as a private input on the authenticated account')
    args=parser.parse_args()
    try:
        manifest=prepare(args.directory)
        print('Verified original archive and evaluation files:',json.dumps(manifest),flush=True)
        if args.upload: upload(args.directory)
    except (RuntimeError,ValueError,requests.RequestException) as error:
        if isinstance(error,requests.RequestException): print('Network operation failed:',type(error).__name__)
        else: print(error)
        raise SystemExit(1) from None
