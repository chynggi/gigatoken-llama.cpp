"""Capture the pinned Shifter protected-A8 CUDA reference for the complete block-0 FFN."""

import argparse
import ctypes
from pathlib import Path

import numpy as np

from gguf import GGUFWriter
from shifter_sq4_fixture import load_reference, read_projection_rows


def read_input(path, tokens):
    data = np.load(path, allow_pickle=False)
    if data.dtype != np.float32 or data.shape != (tokens, 5120) or not np.isfinite(data).all():
        raise ValueError(f'{path}: expected finite float32 [{tokens},5120]')
    return np.ascontiguousarray(data)


def bf16_to_f32(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def weight_planes(packed, block_bytes):
    blocks = [data.reshape(-1, block_bytes) for data in packed]
    return np.concatenate([b[:, :-1].ravel() for b in blocks] + [b[:, -1] for b in blocks])


def group_dots(weights, codes):
    return np.einsum('rgk,gk->rg', weights.reshape(len(weights), -1, 512),
                     codes.reshape(-1, 512), dtype=np.int32)


def expanded_operands(roles, tensors, rows, k, bits, grouped_trace):
    from shifter_quant import QuantizedTensor

    operands = np.empty((len(roles) * rows, k), np.int8)
    for i, role in enumerate(roles):
        packed, si, so, signs = tensors[role]
        if grouped_trace:
            sums = np.empty((rows, k // 512), np.int32)
            grouped_trace[f'{role}.grouped.accum'] = sums
        # An author decode of complete panels keeps peak host memory bounded.
        for begin in range(0, rows, 128):
            end = begin + 128
            matrix = QuantizedTensor(f'sq{bits}-g8-a1s1-v1', (128, k), packed[begin:end],
                                     scale_in=si[None, :], scale_out=so[begin:end], signs=signs)
            weights = matrix.decode_operands()
            operands[i*rows+begin:i*rows+end] = weights
            if grouped_trace:
                sums[begin:end] = group_dots(weights, grouped_trace[f'{role}.grouped.codes'])
    return operands


def run_projection(oracle, x, residual, roles, tensors, *, grouped=False, grouped_trace=None):
    tokens, k = x.shape
    domains = len(roles)
    rows, bits = (17408, 4) if domains == 2 else (5120, 5)
    if domains == 2 and not np.array_equal(tensors['gate'][3], tensors['up'][3]):
        raise ValueError('Shifter requires matching H512 signs in the gate/up bank')
    if grouped:
        operands = weight_planes([tensors[role][0] for role in roles], 4 * bits + 1)
    else:
        operands = expanded_operands(roles, tensors, rows, k, bits, grouped_trace)
    si = np.concatenate([tensors[role][1] for role in roles])
    so = np.concatenate([tensors[role][2] for role in roles])
    shape = (domains, tokens, k // 512) if grouped else (domains, tokens)
    outputs = {
        'codes': np.empty((domains, tokens, k), np.int8),
        'scales': np.empty(shape, np.float32),
        'counts': np.empty(shape, np.int32),
        'columns': np.empty((*shape, 32), np.int32),
        'values': np.empty((*shape, 32), np.float32),
    }
    accum = None if grouped else np.empty((tokens, domains, rows), np.int32)
    branches = np.empty((tokens, domains, rows), np.float32)
    stored = np.empty((tokens, rows), np.uint16)
    down_stored = np.empty_like(stored) if domains == 1 and not grouped else None
    buffers = [x, operands, si, so, tensors[roles[0]][3], residual,
               *outputs.values(), accum, branches, stored, down_stored]
    if oracle(int(domains == 2), tokens, int(grouped), *(a.ctypes.data if a is not None else None for a in buffers)):
        raise RuntimeError('Shifter protected-A8 FFN CUDA reference failed')
    traces = {}
    for i, role in enumerate(roles):
        prefix = f'{role}.grouped' if grouped else f'{role}.a8'
        for name, data in outputs.items():
            traces[f'{prefix}.{name}'] = data[i]
        if accum is not None:
            traces[f'{prefix}.accum'] = np.ascontiguousarray(accum[:, i, :])
        traces[f'{prefix}.output'] = np.ascontiguousarray(branches[:, i, :])
    if down_stored is not None:
        traces['down.a8.stored'] = bf16_to_f32(down_stored)
    return bf16_to_f32(stored), traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--input', type=Path, required=True, help='captured normalized FFN input, float32 NPY [T,5120]')
    parser.add_argument('--residual', type=Path, required=True, help='matching pre-FFN residual, float32 NPY [T,5120]')
    parser.add_argument('--tokens', type=int, choices=[1, 128], required=True)
    parser.add_argument('--a8-reference', type=Path, required=True, help='trusted library built from tests/shifter-a8-reference.cu')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-revision')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.samefile(p) for p in (args.model, args.input, args.residual, args.a8_reference)):
        parser.error('expected a distinct output path')

    x, residual = (read_input(path, args.tokens) for path in (args.input, args.residual))
    tensors = {role: read_projection_rows(args.model, role, 0, rows, full_ffn=True)
               for role, rows in [('gate', 17408), ('up', 17408), ('down', 5120)]}
    oracle = load_reference(args.a8_reference).shifter_ffn_reference
    oracle.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 15
    oracle.restype = ctypes.c_int
    grouped = {}
    if args.tokens == 1:
        gh, gg = run_projection(oracle, x, None, ('gate', 'up'), tensors, grouped=True)
        gb, gd = run_projection(oracle, gh, residual, ('down',), tensors, grouped=True)
        grouped = {'grouped.hidden': gh, 'grouped.block': gb, **gg, **gd}
    hidden, gu = run_projection(oracle, x, None, ('gate', 'up'), tensors, grouped_trace=grouped)
    block, down = run_projection(oracle, hidden, residual, ('down',), tensors, grouped_trace=grouped)

    writer = GGUFWriter(args.output, 'shifter-ffn-fixture')
    writer.add_string('fixture.reference_contract', '639bb69332431df6ae17f9398bf1805d311cc0bf')
    writer.add_string('fixture.reference_mode', 'token-wide-protected-a8-expanded-s8')
    if grouped:
        writer.add_string('fixture.decode_reference_mode', 'grouped-512-protected-a8-packed')
    if args.source_revision:
        writer.add_string('fixture.source_revision', args.source_revision)
    for role, (packed, si, so, signs) in tensors.items():
        for name, data in [('packed', packed.view(np.int8)), ('scale_in', si), ('scale_out', so), ('signs', signs)]:
            writer.add_tensor(f'{role}.{name}', data)
    for name, data in {'x': x, 'residual': residual, 'ffn.hidden': hidden, 'block.output': block, **gu, **down, **grouped}.items():
        writer.add_tensor(name, data)
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


if __name__ == '__main__':
    main()
