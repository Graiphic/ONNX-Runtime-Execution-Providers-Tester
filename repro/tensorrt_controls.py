"""Validate selected archived fixtures and identify their executed TensorRT partitions."""

import argparse
import base64
from contextlib import chdir
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort

from run_windows import load_libraries, TRT


CUSTOM = ('GatherND', 'Gelu', 'GridSample', 'Pad', 'Range', 'Trilu')
CONTROL_IDS = ('Add:test_add_0', *(f'com.microsoft.{name}:repository_com.microsoft.{name}' for name in CUSTOM))


def reference(case, model, feeds, decode_value):
    if case['expected'] is not None:
        return [decode_value(value) for value in case['expected']], case['oracle']
    node, = model.graph.node
    assert node.domain == 'com.microsoft'
    attributes = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
    if node.op_type == 'GatherND':
        assert not attributes
        data, indices = [feeds[name] for name in node.input]
        expected = data[tuple(np.moveaxis(indices, -1, 0))]
    elif node.op_type == 'Gelu':
        assert not attributes
        x = feeds[node.input[0]]
        erf = np.vectorize(math.erf, otypes=[np.float64])
        expected = (0.5 * x * (1 + erf(x / math.sqrt(2)))).astype(x.dtype)
    elif node.op_type == 'GridSample':
        assert attributes == {'align_corners': 1, 'mode': b'bilinear', 'padding_mode': b'zeros'}
        x, grid = [feeds[name] for name in node.input]
        n, channels, height, width = x.shape
        assert grid.shape[0] == n and grid.shape[-1] == 2
        expected = np.empty((n, channels, *grid.shape[1:3]), dtype=x.dtype)
        for batch, row, column in np.ndindex(grid.shape[:3]):
            gx, gy = map(float, grid[batch, row, column])
            ix, iy = (gx + 1) * (width - 1) / 2, (gy + 1) * (height - 1) / 2
            left, top = math.floor(ix), math.floor(iy)
            assert 0 <= left < width - 1 and 0 <= top < height - 1
            wx, wy = ix - left, iy - top
            src = x[batch].astype(np.float64, copy=False)
            upper = (1 - wx) * src[:, top, left] + wx * src[:, top, left + 1]
            lower = (1 - wx) * src[:, top + 1, left] + wx * src[:, top + 1, left + 1]
            expected[batch, :, row, column] = (1 - wy) * upper + wy * lower
    elif node.op_type == 'Pad':
        assert attributes == {'mode': b'constant'} and len(node.input) == 2
        data, pads = [feeds[name] for name in node.input]
        before, after = np.split(pads, 2)
        expected = np.pad(data, tuple(zip(before, after, strict=True)), mode='constant')
    elif node.op_type == 'Range':
        assert not attributes
        start, limit, step = [feeds[name] for name in node.input]
        expected = np.arange(start.item(), limit.item(), step.item(), dtype=start.dtype)
    elif node.op_type == 'Trilu':
        assert attributes == {'upper': 1} and len(node.input) == 1
        expected = np.triu(feeds[node.input[0]])
    else:
        raise ValueError(f'No independent reference defined for {case["operator"]}')
    return [expected], 'independent NumPy reference for this fixture'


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
    target_matches = []
    with TemporaryDirectory(prefix='ort-trt-control-') as scratch, chdir(scratch):
        options, providers = session_config(TRT, Path(scratch) / 'profile')
        providers[0][1]['trt_dump_subgraphs'] = 'True'
        session = ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=providers, enable_fallback=False)
        outputs = session.run(None, feeds)
        placement = read_placement(Path(session.end_profiling()), target_names, TRT)
        named = {(node.name, node.domain, node.op_type) for node in model.graph.node if node.name in target_names}
        for event in placement['kernel_events']:
            event_name = event['node']
            if event['provider'] != TRT or Path(event_name).name != event_name:
                continue
            partition = Path(f'{event_name}.onnx')
            if partition.is_file():
                dump = onnx.load(partition, load_external_data=False)
                actual_nodes = {(node.name, node.domain, node.op_type) for node in dump.graph.node}
                if matched := sorted(named & actual_nodes):
                    target_matches.append({'event': event, 'matching_nodes': [list(node) for node in matched],
                                           'partition_sha256': hashlib.sha256(partition.read_bytes()).hexdigest()})
    compare_typed(outputs, expected)
    assert {node[0] for partition in target_matches for node in partition['matching_nodes']} == set(target_names) and target_names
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
