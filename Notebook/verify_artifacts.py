"""Check a downloaded full Kaggle run before using it as report evidence."""

import argparse
import json
import math
import re
from pathlib import Path

SOURCE_ID = '1Exc6QumR2r0aFUtfHOdAgle4F4I9zwF3'


def verify(root):
    def read(name):
        return json.loads((root/name).read_text())
    provenance = read('dataset_provenance.json')
    assert provenance['source_id'] == SOURCE_ID, 'Wrong dataset source'
    assert re.fullmatch('[a-f0-9]{64}', provenance['archive_sha256']), 'Missing archive fingerprint'
    assert provenance['source_url'] == f'https://drive.google.com/file/d/{SOURCE_ID}/view'
    config, summary, audit = read('config.json'), read('training_summary.json'), read('data_audit.json')
    assert config['profile'] == summary['profile'] == 'full', 'Smoke output cannot be used as full evidence'
    assert summary['complete'] and summary['completed_epochs'] == config['epochs'], 'Training is partial'
    assert summary['archive_sha256'] == provenance['archive_sha256']
    assert not audit['errors'] and not any(audit['train_test_duplicate_pixels'].values())
    history = read('history.json')
    assert [r['epoch'] for r in history] == list(range(1, config['epochs']+1)), 'Incomplete history'
    expected = max(audit['trainA']['count'], audit['trainB']['count'])
    for row in history:
        assert row['images'] == expected, 'Partial training epoch'
        assert all(math.isfinite(row[k]) for k in ('G','D_A','D_B','cycle','identity'))
    inference, selection = read('inference_summary.json'), read('test_selection.json')
    assert inference['archive_sha256'] == provenance['archive_sha256']
    assert inference['epoch'] == summary['completed_epochs']
    assert inference['output_count'] == audit['testA']['count'] == len(selection['all_testA'])
    assert selection['used_for_model_selection'] is False
    assert len(selection['selected']) == len(set(selection['selected'])) == 10
    pairs = list((root/'comparisons').glob('*.png'))
    assert len(pairs) == 10, 'Exactly ten comparison pairs are required'
    assert (root/'training_curves.png').is_file() and (root/'ten_comparisons.png').is_file()
    return dict(epochs=summary['completed_epochs'], test_images=inference['output_count'],
                comparisons=len(pairs), archive_sha256=provenance['archive_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_directory), indent=2))
    print('Structural evidence checks passed. Visual review and executed-cell checks are still required.')
