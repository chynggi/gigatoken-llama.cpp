import runpy
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

fixture_script = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'examples/shifter_sq4_fixture.py'))
read_gate_rows = fixture_script['read_gate_rows']


def string(value):
    data = value.encode()
    return struct.pack('<Q', len(data)) + data


def gate_file(path, *, dtype=0x7f020004, domains=1, missing=False, sign=0x3f80, role='gate', block_bytes=17,
              order='signs,hadamard,scale_in', extra_feature=False):
    k, rows = 512, 3
    stride = k // 32 * block_bytes
    tensors = [
        ('weight', [k, rows], dtype, b''.join(bytes([r]) * stride for r in range(rows))),
        ('scale_out', [rows], 30, struct.pack('<3H', 0x3f80, 0x4000, 0x4040)),
        ('scale_in', [k, domains], 30, struct.pack('<H', 0x3f80) * k * domains),
        ('h512_signs', [k, 1], 30, struct.pack('<H', sign) * k),
    ]
    if missing:
        tensors.pop(1)
    metadata = {'shifter.schema': 'shifter-ggml-0.1', 'shifter.profile': 'qwen35-dense-sq',
                'shifter.rotation': 'normalized-signed-hadamard-512', 'shifter.rotation_order': order}
    header = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(metadata) + 1)
    for key, value in metadata.items():
        header += string(key) + struct.pack('<I', 8) + string(value)
    features = ['signed-h512-v1', 'channel-scales-v1', 'row-domains-v1']
    if extra_feature:
        features.append('future-feature')
    header += string('shifter.required_features') + struct.pack('<IIQ', 9, 8, len(features))
    header += b''.join(string(feature) for feature in features)
    data = bytearray()
    for name, dims, kind, blob in tensors:
        data.extend(bytes(-len(data) % 32))
        header += string('blk.0.ffn_' + role + '.' + name) + struct.pack('<I', len(dims))
        header += struct.pack('<' + 'Q'*len(dims), *dims) + struct.pack('<IQ', kind, len(data))
        data.extend(blob)
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def test_middle_row(tmp_path):
    p = tmp_path / 'model.gguf'
    gate_file(p)
    packed, si, so, signs = read_gate_rows(p, 1, 1)
    assert packed.shape == (1, 272) and np.all(packed == 1)
    np.testing.assert_array_equal(so, [2.0])
    assert si.shape == signs.shape == (512,)
    assert np.all(si == 1) and np.all(signs == 1)


@pytest.mark.parametrize('role,bits', [('gate', 4), ('up', 4), ('down', 5)])
def test_ffn_role_controls_packed_width(tmp_path, role, bits):
    path = tmp_path / 'model.gguf'
    block_bytes = 4 * bits + 1
    gate_file(path, role=role, dtype=0x7f020000 + bits, block_bytes=block_bytes)
    packed, si, so, signs = fixture_script['read_projection_rows'](path, role, 1, 1)
    assert packed.shape == (1, 16 * block_bytes) and np.all(packed == 1)
    assert np.all(si == 1) and np.all(signs == 1) and so.tolist() == [2.]


def test_ffn_down_rejects_sq4_type(tmp_path):
    path = tmp_path / 'model.gguf'
    gate_file(path, role='down')
    with pytest.raises(ValueError, match='weight'):
        fixture_script['read_projection_rows'](path, 'down', 0, 1)


def test_full_ffn_rejects_slice_geometry(tmp_path):
    path = tmp_path / 'model.gguf'
    gate_file(path)
    with pytest.raises(ValueError, match='complete block-0'):
        fixture_script['read_projection_rows'](path, 'gate', 0, 3, full_ffn=True)


@pytest.mark.parametrize('block_bytes', [17, 21])
def test_grouped_reference_separates_base_and_group_planes(monkeypatch, block_bytes):
    examples = Path(__file__).resolve().parents[1] / 'examples'
    monkeypatch.syspath_prepend(str(examples))
    ffn = runpy.run_path(str(examples / 'shifter_ffn_fixture.py'))
    packed = np.arange(4 * block_bytes, dtype=np.uint8).reshape(4, block_bytes)
    actual = ffn['weight_planes']([packed[:2], packed[2:]], block_bytes)
    np.testing.assert_array_equal(actual, np.concatenate([packed[:, :-1].ravel(), packed[:, -1]]))


def test_group_dots_use_int32(monkeypatch):
    examples = Path(__file__).resolve().parents[1] / 'examples'
    monkeypatch.syspath_prepend(str(examples))
    ffn = runpy.run_path(str(examples / 'shifter_ffn_fixture.py'))
    weights = np.full((2, 1024), -64, np.int8)
    weights[1, :] = 62
    codes = np.full((1, 1024), 127, np.int8)
    codes[0, 512:] = -127
    actual = ffn['group_dots'](weights, codes)
    assert actual.dtype == np.int32
    np.testing.assert_array_equal(actual, [[-4161536, 4161536], [4031488, -4031488]])


@pytest.mark.parametrize('start,rows,options,truncate', [
    (-1, 1, {}, False), (2, 2, {}, False), (0, 0, {}, False),
    (0, 1, {'dtype': 0x7f020005}, False), (0, 1, {'domains': 2}, False),
    (0, 1, {'missing': True}, False), (0, 1, {'sign': 0}, False), (0, 1, {}, True),
    (0, 1, {'order': 'scale_in,hadamard,signs'}, False), (0, 1, {'extra_feature': True}, False),
])
def test_invalid_gate(tmp_path, start, rows, options, truncate):
    p = tmp_path / 'model.gguf'
    gate_file(p, **options)
    if truncate:
        p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError):
        read_gate_rows(p, start, rows)


def test_output_alias(tmp_path, monkeypatch):
    p = tmp_path / 'model.gguf'
    gate_file(p)
    alias = tmp_path / 'alias.gguf'
    alias.hardlink_to(p)
    before = p.read_bytes()
    monkeypatch.setattr(sys, 'argv', ['fixture', str(p), '--rows', '1', '--tokens', '1', '--output', str(alias)])
    with pytest.raises(SystemExit) as exc:
        fixture_script['main']()
    assert exc.value.code == 2 and p.read_bytes() == before


@pytest.mark.parametrize('arg,invalid', [
    (1, np.zeros((1, 5120), np.int8)),
    (2, np.ones(5120, np.float16)),
    (4, np.ones(10240, np.float32)[::2]),
])
def test_a8_reference_rejects_invalid_buffers(tmp_path, arg, invalid):
    args = [np.zeros((1, 5120), np.float32), np.zeros((128, 5120), np.int8),
            np.ones(5120, np.float32), np.ones(128, np.float32), np.ones(5120, np.float32)]
    args[arg] = invalid
    with pytest.raises(ValueError, match='aligned contiguous'):
        fixture_script['protected_a8_reference'](tmp_path / 'unused', *args)
