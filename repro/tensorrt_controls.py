"""Validate selected archived fixtures and identify their executed TensorRT partitions."""

import argparse
import base64
from contextlib import chdir
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import onnx
import onnxruntime as ort

from run_windows import load_libraries, TRT


CUSTOM = ('GatherND', 'Gelu', 'GridSample', 'Pad', 'Range', 'Trilu')
CONTROL_IDS = ('Add:test_add_0', *(f'com.microsoft.{name}:repository_com.microsoft.{name}' for name in CUSTOM))


def reference(case, model, feeds, decode_value):
    if case['expected'] is not None:
        return [decode_value(value) for value in case['expected']], case['oracle']
    from microsoft_reference import microsoft_reference

    expected, oracle = microsoft_reference(model, feeds)
    if expected is None:
        raise ValueError(f'No independent reference defined for {case["operator"]}')
    return expected, oracle


def run_case(case, op_version):
    from inference import name_targets, read_placement
    from typed_coverage import compare_typed, session_config
    from typed_fixtures import decode_value, encode_value
    from typed_state import canonical_json, digest_bytes

    original = base64.b64decode(case['model'])
    model = onnx.load_from_string(original)
    target_names = name_targets(model, case['operator'])
    feeds = {name: decode_value(value) for name, value in case['inputs'].items()}
    expected, oracle = reference(case, model, feeds, decode_value)
    with TemporaryDirectory(prefix='ort-trt-control-') as scratch, chdir(scratch):
        options, providers = session_config(TRT, Path(scratch) / 'profile')
        session = ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=providers, enable_fallback=False)
        outputs = session.run(None, feeds)
        placement = read_placement(Path(session.end_profiling()), target_names, TRT, model=model, partition_dir=Path(scratch))
    compare_typed(outputs, expected)
    partitions = placement.get('tensorrt_partitions', [])
    assert placement['placement'] == 'DIRECT' and partitions
    assert {node['name'] for partition in partitions for node in partition['targets']} == set(target_names)
    target_matches = [{'event': {'node': item['event'], 'op': item['op'], 'provider': item['provider']},
                       'matching_nodes': [[target['name'], target['domain'], target['op']] for target in item['targets']],
                       'partition_sha256': item['partition_sha256']} for item in partitions]
    return {'model_opset': op_version, 'id': case['id'], 'operator': case['operator'], 'onnxruntime': ort.__version__,
            'model_sha256': digest_bytes(original), 'source_fixture_sha256': digest_bytes(canonical_json(case)),
            'expected_sha256': digest_bytes(canonical_json([encode_value(value) for value in expected])),
            'validation': 'PASS', 'oracle': oracle, 'observed_providers': placement['providers'],
            'executed_tensor_rt_partitions': target_matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('source', 'fixtures', 'output', 'cuda-dlls', 'cudnn-dlls', 'tensorrt-dlls'):
        parser.add_argument(f'--{argument}', type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from typed_state import read_manifest

    args.provider = TRT
    handles = load_libraries(args)
    inventory, records, _ = read_manifest(args.fixtures)
    selected = {case['id']: case for case in records if case['id'] in CONTROL_IDS}
    if selected.keys() != set(CONTROL_IDS):
        raise ValueError('The fixture manifest does not contain all seven controls')
    try:
        evidence = [run_case(selected[case], inventory['model_opset']) for case in CONTROL_IDS]
    finally:
        for handle in handles:
            if hasattr(handle, 'close'):
                handle.close()
    args.output.write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f'Validated {len(evidence)} outputs and matched their executed TensorRT partitions.')


if __name__ == '__main__':
    main()
