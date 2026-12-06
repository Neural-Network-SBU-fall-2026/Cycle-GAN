"""Check a downloaded full Kaggle run before using it as report evidence."""

import argparse
import json
import math
import re
import csv
import hashlib
from pathlib import Path

SOURCE_ID = '1Exc6QumR2r0aFUtfHOdAgle4F4I9zwF3'


def verify(root):
    def read(name):
        return json.loads((root/name).read_text())
    provenance = read('dataset-provenance.json')
    assert provenance['source_id'] == SOURCE_ID, 'Wrong dataset source'
    assert re.fullmatch('[a-f0-9]{64}', provenance['archive_sha256']), 'Missing archive fingerprint'
    assert provenance['source_url'] == f'https://drive.google.com/uc?id={SOURCE_ID}'
    run, audit = read('run.json'), read('dataset-audit.json')
    settings=run['settings']
    assert run['artifact_schema'] == 2 and run['execution_backend'] == 'kaggle', 'A traced Kaggle run is required'
    assert settings['max_steps_per_epoch'] == 0, 'Smoke output cannot be used as full evidence'
    assert run['dataset_provenance'] == audit['provenance'] == provenance
    assert run['dataset_content_sha256'] == audit['content_sha256']
    assert not audit['exact_train_test_overlap'] and not audit['pixel_train_test_overlap']
    assert all(not audit[s]['unreadable'] for s in ('trainA','trainB','testA','testB'))
    expected=settings['epochs']*math.ceil(audit['trainA']['count']/settings['batch'])
    assert run['steps'] == expected, 'Incomplete training schedule'
    with (root/'training-losses.csv').open() as file:
        history=list(csv.DictReader(file))
    steps=[int(r['step']) for r in history]
    assert len(history)>1 and steps == sorted(set(steps)) and steps[-1] == expected
    assert int(history[-1]['epoch']) == settings['epochs']
    losses=('g_ab','g_ba','d_a','d_b','cycle_a','cycle_b','identity_a','identity_b')
    assert all(math.isfinite(float(r[k])) for r in history for k in losses)
    def digest(path):
        with path.open('rb') as file: return hashlib.file_digest(file,'sha256').hexdigest()
    assert digest(root/'generators.pt') == run['checkpoint_sha256']
    metric=read('distribution-metric.json')
    assert metric['checkpoint_steps'] == run['steps']
    assert metric['checkpoint_sha256'] == run['checkpoint_sha256']
    assert metric['dataset_content_sha256'] == audit['content_sha256']
    assert metric['samples_per_domain'] == [audit['testA']['count'],audit['testB']['count']]
    assert all(math.isfinite(metric[g][k]) for g in ('identity_vs_testB','translated_vs_testB')
               for k in ('all_images','subset_mean','subset_std'))
    assert len(run['test_paths']) == len(set(run['test_paths'])) == 10
    assert all(p.startswith('testA/') for p in run['test_paths'])
    assert all((root/name).is_file() for name in
               ('training-domains.jpg','training-losses.png','held-out-comparisons.jpg'))
    return dict(epochs=settings['epochs'],training_batches=run['steps'],
                test_images=metric['samples_per_domain'],comparisons=10,
                archive_sha256=provenance['archive_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_directory), indent=2))
    print('Structural evidence checks passed. Visual review and executed-cell checks are still required.')
