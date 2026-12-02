import json
import struct
import sys
import numpy as np
import pytest

from gguf.gguf_reader import GGUFReader
from gguf.scripts import gguf_dump


def _write_gguf(path, n_dims_field, dims, offset=0, dtype=0):
    buf = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)  # version 3, 1 tensor, 0 kv
    name = b'bad_tensor'
    buf += struct.pack('<Q', len(name)) + name
    buf += struct.pack('<I', n_dims_field)
    for d in dims:
        buf += struct.pack('<Q', d)
    buf += struct.pack('<I', dtype)
    buf += struct.pack('<Q', offset)  # tensor offset
    buf += b'\x00' * 64
    path.write_bytes(buf)


def test_n_dims_upper_bound(tmp_path):
    # crafted file claims 1_000_000 dims; must be rejected, not read past EOF
    p = tmp_path / 'evil_ndims.gguf'
    _write_gguf(p, 1_000_000, [1] * 8)
    with pytest.raises(ValueError, match='exceeds GGML_MAX_DIMS'):
        GGUFReader(p)


def test_dims_product_no_uint64_wraparound(tmp_path):
    # dims whose true product overflows uint64; np.prod would wrap to 4 and
    # silently pass an undersized read. The reader must not accept it.
    dims = [4194305, 4194305, 211106198978564]
    assert int(np.prod(np.array(dims, dtype=np.uint64))) == 4  # the wrap bug
    p = tmp_path / 'evil_overflow.gguf'
    _write_gguf(p, len(dims), dims)
    with pytest.raises(ValueError):
        GGUFReader(p)


def test_tensor_offset_no_uint64_wraparound(tmp_path):
    # offset 2**64 - 1 must be rejected, not wrap around
    p = tmp_path / 'evil_offset.gguf'
    _write_gguf(p, 1, [4], offset=2**64 - 1)
    with pytest.raises(ValueError, match='exceeds file size'):
        GGUFReader(p)


def test_private_tensor_directory(tmp_path):
    p = tmp_path / 'private.gguf'
    _write_gguf(p, 2, [512, 64], dtype=0x7f020004)
    with pytest.raises(ValueError, match='GGMLQuantizationType'):
        GGUFReader(p)
    reader = GGUFReader(p, skip_tensor_data=True)
    field, = reader.tensor_fields
    assert field.name == 'bad_tensor'
    assert field.parts[3].tolist() == [512, 64]
    assert int(field.parts[4][0]) == 0x7f020004
    assert reader.tensors == []
    truncated = tmp_path / 'truncated.gguf'
    truncated.write_bytes(p.read_bytes()[:field.offset + sum(part.nbytes for part in field.parts) - 1])
    with pytest.raises(ValueError, match='Truncated GGUF tensor directory'):
        GGUFReader(truncated, skip_tensor_data=True)


def test_dump_private_tensor_directory(tmp_path, monkeypatch, capsys):
    p = tmp_path / 'private.gguf'
    _write_gguf(p, 2, [512, 64], offset=32, dtype=0x7f020004)
    monkeypatch.setattr(sys, 'argv', ['gguf-dump', str(p), '--tensor-directory', '--json'])
    gguf_dump.main()
    assert json.loads(capsys.readouterr().out) == [
        {'name': 'bad_tensor', 'shape': [512, 64], 'type_id': 0x7f020004, 'data_offset': 128}]
    monkeypatch.setattr(sys, 'argv', ['gguf-dump', str(p), '--no-tensors', '--json'])
    gguf_dump.main()
    result = json.loads(capsys.readouterr().out)
    assert result['metadata']['GGUF.tensor_count']['value'] == 1
    assert result['tensors'] == {}
