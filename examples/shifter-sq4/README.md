# Shifter first-block FFN probe

`test-shifter-sq4 --ffn` evaluates the dense feed-forward network of block 0 on CUDA. It reads two packed SQ4 projections with 5,120 input channels and 17,408 outputs, followed by a packed SQ5 down projection back to 5,120 channels. The probe takes the normalized input and the matching pre-normalization residual. Both are rounded to BF16 at the input boundary.

The gate and up projections use their own signs and channel scales. The paired kernel keeps both projections in FP32 through `SiLU(gate) * up` and stores the product in BF16. Down applies its output scale and adds the BF16 residual before the final BF16 store. Decode reads the packed weights into registers. Prefill feeds unpacked tiles to integer Tensor Cores. No expanded weight matrix is needed by the native CUDA kernels.

## Build and run

Enable tests and CUDA in a llama.cpp build. Set the job count to the number of physical CPU cores on the build machine. On the eight-core Windows test host:

```powershell
cmake -S . -B build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON -DBUILD_SHARED_LIBS=ON
cmake --build build --target test-shifter-sq4 --parallel 8
ctest --test-dir build -R test-shifter-sq4 --output-on-failure
```

The offline tests exercise packed codes, sparse corrections, tile boundaries and BF16 rounding. The checkpoint comparison additionally needs a fixture for each prompt shape. Build the independent reference library in an x64 Visual Studio developer shell with CUDA. Use the Shifter checkout at `639bb69332431df6ae17f9398bf1805d311cc0bf` and its Python `shifter_quant` package with the compiled native codec. Install this fork's `gguf-py` in the same Python environment. [Shifter source](https://github.com/yufenghuang/shifter/tree/639bb69332431df6ae17f9398bf1805d311cc0bf)

Set `$model` to the checkpoint file, `$shifter` to the Shifter checkout and `$capture` to the input directory. Use the same prompt history for both taps. For the reference measurements, `prompt-prefill.npy` and `residual-prefill.npy` contain 128 token rows and both decode files contain the next token in that context. All arrays are finite float32 with 5,120 columns. Capture `attn_post_norm-0` for the normalized input and `attn_residual-0` for the skip connection. The checkpoint revision is pinned below. [Qwen3.8-27B-SQ4-GGUF](https://huggingface.co/hif1000/Qwen3.8-27B-SQ4-GGUF/tree/a01e4cf8b4b79d77097ed66ba5e3ad6b63046c04)

```powershell
$oracle = Join-Path $env:TEMP 'shifter-ffn-reference.dll'
$inc = Join-Path $shifter 'components/shifter-quant/include'
nvcc --threads 8 -std=c++20 -arch=sm_120 --shared "-I$inc" -Xcompiler "/MD /EHsc /utf-8 /Zc:preprocessor" tests/shifter-a8-reference.cu -o $oracle -lcublas -lcublasLt
foreach ($case in 'decode', 'prefill') {
    $tokens = if ($case -eq 'decode') { 1 } else { 128 }
    $fixture = Join-Path $env:TEMP "ffn-$case.gguf"
    python gguf-py/examples/shifter_ffn_fixture.py $model --tokens $tokens --input "$capture/prompt-$case.npy" --residual "$capture/residual-$case.npy" --a8-reference $oracle --source-revision a01e4cf8b4b79d77097ed66ba5e3ad6b63046c04 --output $fixture
    build/bin/test-shifter-sq4.exe --backend CUDA0 --ffn --fixture $fixture --bench
}
```

The token-wide reference uses the author's CUDA activation quantizer, expanded INT8 matrix multiply and epilogues. At one token, the probe also checks the author's default packed decode kernels. They select a new scale and outliers for each 512-channel group and combine scaled contributions in FP32. The fixture records each group's integer dot separately using the author's decoded weight operands and captured activation codes. At 128 tokens the reference uses token-wide scales.

The probe compares INT8 codes, scales, valid outlier indices and values, INT32 dots, and corrected FP32 projections, followed by the BF16 product and residual output. Benchmark timings use CUDA events with resident inputs and weights. Each measurement has five warmups and twenty samples. The harness measures separate and paired gate/up plus the complete paired FFN in forward and reverse order.

## Checkpoint results

On an RTX 5060 Laptop GPU with CUDA 13.5, both gate/up paths matched the author's BF16 SwiGLU output. The paired FFN matched all 5,120 residual output words for the continuation token and all 655,360 words for the 128-token prompt. The 512-channel decode comparison covered 522,240 integer group dots. The prefill down projection contained 610 protected outliers. The prefill residual output also matched a separate run of the author's packed weight kernels.

| Input and activation quantizer | Separate gate/up + SwiGLU (ms) | Paired gate/up + SwiGLU (ms) | Paired FFN including residual (ms) |
|---|---:|---:|---:|
| Decode, grouped by 512 channels | 0.3874 | 0.3628 | 0.6010 |
| Decode, token-wide | 0.4243 | 0.3836 | 0.6649 |
| Prefill, 128 tokens, token-wide | 1.2522 | 1.3304 | 2.4327 |

Each table entry is the median of twelve run medians, six in each order. These measurements cover block 0 from the two input taps to the residual output. The separate prefill gate/up path was faster on this device. Against FP32 projections using the same checkpoint weights dequantized with the author's codec, the final BF16 residual output had relative L2 errors of 0.3632% for grouped decode and 0.7843% for prefill.
