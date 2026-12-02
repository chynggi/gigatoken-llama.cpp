"""Make a standard GGUF reference fixture for test-shifter-sq4."""

import argparse
import ctypes
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from gguf import GGUFEndian, GGUFReader, GGUFValueType, GGUFWriter


def read_gate_rows(path: Path, row_start: int, rows: int):
    return read_projection_rows(path, 'gate', row_start, rows)


def read_projection_rows(path: Path, role: str, row_start: int, rows: int, *, full_ffn: bool = False):
    bits = {'gate': 4, 'up': 4, 'down': 5}[role]
    prefix = f'blk.0.ffn_{role}.'
    reader = GGUFReader(path, skip_tensor_data=True)
    for key, value in [('shifter.schema', 'shifter-ggml-0.1'), ('shifter.profile', 'qwen35-dense-sq'),
                       ('shifter.rotation', 'normalized-signed-hadamard-512'),
                       ('shifter.rotation_order', 'signs,hadamard,scale_in')]:
        field = reader.get_field(key)
        if field is None or field.contents() != value:
            raise ValueError(f'unsupported {key}')
    field = reader.get_field('shifter.required_features')
    if field is None or field.types != [GGUFValueType.ARRAY, GGUFValueType.STRING] or sorted(field.contents()) != [
        'channel-scales-v1', 'row-domains-v1', 'signed-h512-v1',
    ]:
        raise ValueError('unsupported Shifter features')
    if reader.alignment != 32 or any(key.startswith('shifter.projection.' + prefix) for key in reader.fields):
        raise ValueError('unsupported alignment or per-projection override')

    tensors = {}
    offsets = []
    for field in reader.tensor_fields:
        _, _, _, dims, kind, offset = field.parts
        start = reader.data_offset + int(offset[0])
        offsets.append(start)
        if field.name.startswith(prefix):
            tensors[field.name[len(prefix):]] = (tuple(map(int, dims)), int(kind[0]), start)
    required = ('weight', 'scale_in', 'scale_out', 'h512_signs')
    if any(name not in tensors for name in required):
        raise ValueError(f'missing FFN {role} tensor')
    shape, _, _ = tensors['weight']
    if len(shape) != 2:
        raise ValueError('expected a matrix')
    k, height = shape
    if full_ffn:
        expected = (17408, 5120) if role == 'down' else (5120, 17408)
        if (k, height) != expected or row_start != 0 or rows != height:
            raise ValueError(f'expected the complete block-0 {role} matrix')
    if not k or k % 512 or rows <= 0 or row_start < 0 or row_start + rows > height:
        raise ValueError('invalid SQ4 geometry or row range')
    stride = k // 32 * (4 * bits + 1)
    specs = [
        ('weight', shape, 0x7f020000 + bits, height*stride, row_start*stride, rows*stride),
        ('scale_in', (k, 1), 30, 2*k, 0, 2*k),
        ('scale_out', (height,), 30, 2*height, 2*row_start, 2*rows),
        ('h512_signs', (k, 1), 30, 2*k, 0, 2*k),
    ]
    data = []
    for name, dims, kind, extent, skip, size in specs:
        actual_dims, actual_kind, start = tensors[name]
        end = min((off for off in offsets if off > start), default=reader.data.size)
        if (actual_dims != dims or actual_kind != kind or offsets.count(start) != 1
                or start + extent > min(end, reader.data.size)):
            raise ValueError(f'invalid {name} type, shape or payload extent')
        data.append(reader.data[start + skip:start + skip + size])

    endian = '<' if reader.endianess == GGUFEndian.LITTLE else '>'
    si, so, signs = [(a.view(endian + 'u2').astype(np.uint32) << 16).view(np.float32) for a in data[1:]]
    if not np.isfinite(si).all() or not np.isfinite(so).all() or not np.isin(signs, [-1, 1]).all():
        raise ValueError('invalid SQ4 channel scales or Hadamard signs')
    return data[0].reshape(rows, stride), si, so, signs


def load_reference(library: Path):
    with ExitStack() as dll_search:
        if os.name == 'nt' and 'CUDA_PATH' in os.environ:
            for subdir in ('bin/x64', 'bin'):
                path = Path(os.environ['CUDA_PATH']) / subdir
                if path.is_dir():
                    dll_search.enter_context(os.add_dll_directory(str(path)))
        return ctypes.CDLL(str(library.resolve()))


def protected_a8_reference(library: Path, x, weights, si, so, signs, *, benchmark: bool = False):
    if x.ndim != 2 or so.ndim != 1:
        raise ValueError('invalid activation or scale_out shape')
    tokens, k = x.shape
    rows = so.size
    if k != 5120 or not 0 < rows <= 17408 or rows % 128 or not 0 < tokens <= np.iinfo(np.int32).max // rows:
        raise ValueError('the protected-a8 oracle requires K=5120 and complete 128-row panels')
    for array, shape, dtype in ((x, (tokens, k), np.float32), (weights, (rows, k), np.int8),
                                (si, (k,), np.float32), (so, (rows,), np.float32), (signs, (k,), np.float32)):
        if array.shape != shape or array.dtype != dtype or not array.flags.c_contiguous or not array.flags.aligned:
            raise ValueError(f'expected an aligned contiguous {dtype} array of shape {shape}')
    module = load_reference(library)
    oracle = module.shifter_gate_reference_bench if benchmark else module.shifter_gate_reference
    median_ms = ctypes.c_float()
    oracle.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 13 + (
        [ctypes.POINTER(ctypes.c_float)] if benchmark else [])
    oracle.restype = ctypes.c_int
    outputs = {
        'a8.codes': np.empty((tokens, k), np.int8),
        'a8.scales': np.empty(tokens, np.float32),
        'a8.counts': np.empty(tokens, np.int32),
        'a8.columns': np.empty((tokens, 32), np.int32),
        'a8.values': np.empty((tokens, 32), np.float32),
        'a8.accum': np.empty((tokens, rows), np.int32),
        'a8.output': np.empty((tokens, rows), np.float32),
    }
    stored = np.empty((tokens, rows), np.uint16)
    arrays = (x, weights, si, so, signs, *outputs.values(), stored)
    timing = (ctypes.byref(median_ms),) if benchmark else ()
    if oracle(rows, tokens, *(a.ctypes.data for a in arrays), *timing):
        raise RuntimeError('Shifter protected-a8 CUDA reference failed')
    if benchmark:
        print(f'author-protected-a8 T={tokens} R={rows} K={k} warmup=5 samples=20 median_ms={median_ms.value:.6f}')
    outputs['a8.stored'] = (stored.astype(np.uint32) << 16).view(np.float32)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--row-start', type=int, default=0)
    parser.add_argument('--rows', type=int, required=True)
    parser.add_argument('--tokens', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-revision', help='source checkpoint revision, if known')
    parser.add_argument('--include-reference-weight', action='store_true')
    parser.add_argument('--a8-reference', type=Path, help='trusted library built from tests/shifter-a8-reference.cu')
    parser.add_argument('--bench-a8-reference', action='store_true', help='time the author CUDA gate with resident inputs')
    parser.add_argument('--input', type=Path, help='optional NPY float32 [tokens,K] activation matrix')
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error('expected a positive token count')
    if args.bench_a8_reference and not args.a8_reference:
        parser.error('--bench-a8-reference requires --a8-reference')
    if args.output.exists() and any(p and p.exists() and args.output.samefile(p)
                                    for p in (args.model, args.input, args.a8_reference)):
        parser.error('expected a distinct output path')
    from shifter_quant import QuantizedTensor

    packed, si, so, signs = read_gate_rows(args.model, args.row_start, args.rows)
    k = si.size
    if args.input:
        x = np.load(args.input, allow_pickle=False)
        if x.shape != (args.tokens, k) or x.dtype != np.float32 or not np.isfinite(x).all():
            parser.error('expected a finite float32 [tokens,K] input')
        x = np.ascontiguousarray(x)
    else:
        x = np.random.default_rng(261133080).standard_normal((args.tokens, k), dtype=np.float32)
    x64 = x.astype(np.float64)
    expected = np.empty((args.tokens, args.rows), np.float32)
    weight = np.empty((args.rows, k), np.float32) if args.include_reference_weight else None
    operands = np.empty((args.rows, k), np.int8) if args.a8_reference else None
    for start in range(0, args.rows, 128):
        end = min(start + 128, args.rows)
        matrix = QuantizedTensor('sq4-g8-a1s1-v1', (end-start, k), packed[start:end],
                                 scale_in=si[None, :], scale_out=so[start:end], signs=signs)
        w = matrix.dequantize(np.float32)
        expected[:, start:end] = x64 @ w.astype(np.float64).T
        if weight is not None:
            weight[start:end] = w
        if operands is not None:
            operands[start:end] = matrix.decode_operands()

    a8 = protected_a8_reference(args.a8_reference, x, operands, si, so, signs,
                                benchmark=args.bench_a8_reference) if operands is not None else {}

    writer = GGUFWriter(args.output, 'shifter-sq4-fixture')
    if args.source_revision:
        writer.add_string('fixture.source_revision', args.source_revision)
    writer.add_string('fixture.reference_contract', '639bb69332431df6ae17f9398bf1805d311cc0bf')
    writer.add_uint64('fixture.row_start', args.row_start)
    for name, tensor in [('packed', packed.view(np.int8)), ('scale_in', si), ('scale_out', so),
                         ('signs', signs), ('x', x), ('expected', expected)]:
        writer.add_tensor(name, tensor)
    if weight is not None:
        writer.add_tensor('reference_weight', weight)
    for name, tensor in a8.items():
        writer.add_tensor(name, tensor)
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


if __name__ == '__main__':
    main()
