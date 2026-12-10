"""Prepare the same numerical controls for any provider in the typed campaign."""

import argparse
import base64
from pathlib import Path
import sys

import onnx

from tensorrt_controls import CONTROL_IDS, reference


def prepare(source, fixtures, output):
    sys.path.insert(0, str(source.resolve()))
    from typed_fixtures import decode_value, encode_value
    from typed_state import canonical_json, read_manifest

    inventory, records, _ = read_manifest(fixtures)
    candidates = {case['id']: case for case in records if case['id'] in CONTROL_IDS}
    if candidates.keys() != set(CONTROL_IDS):
        raise ValueError('The fixture manifest does not contain all seven controls')
    controls = []
    for key in CONTROL_IDS:
        case = candidates[key]
        model = onnx.load_from_string(base64.b64decode(case['model']))
        feeds = {name: decode_value(value) for name, value in case['inputs'].items()}
        expected, oracle = reference(case, model, feeds, decode_value)
        controls.append({**case, 'expected': [encode_value(value) for value in expected], 'oracle': oracle})
    output.mkdir(parents=True, exist_ok=True)
    (output / 'fixtures.jsonl').write_bytes(b''.join(canonical_json(row) + b'\n' for row in controls))
    (output / 'inventory.json').write_bytes(canonical_json({'model_opset': inventory['model_opset'], 'fixture_count': len(controls)}) + b'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('source', 'fixtures', 'output'):
        parser.add_argument(f'--{argument}', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.fixtures, args.output)
