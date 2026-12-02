# Shifter SQ4 단일 선형층 재현 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 공개 Qwen3.8-27B-SQ4의 `blk.0.ffn_gate` 선형층 하나를 대상으로, 입력에서 SiLU 적용 전 출력까지 CPU 및 CUDA 결과를 저자 FP32 기준값과 비교한다.

**Architecture:** 저자의 라이브러리로 원래 기저의 가중치를 복원해 독립적인 정답을 만든다. 포크 쪽은 압축 블록을 자체 디코딩하고 입력에 signed H512를 적용한다. 두 경로가 같은 출력을 내는지 기존 ggml 연산으로 검증한 뒤 native A8 커널의 착수 여부를 결정한다.

**Tech Stack:** C++17, ggml CPU/CUDA, Python 3 및 NumPy, gguf-py, CMake/CTest. 저자 라이브러리는 기준 데이터 생성 시에만 사용한다.

**Spec:** 이 문서의 [수치 계약](#수치-계약)과 아래 고정된 참조 구현. 대상 포크 기준 커밋은 `b88cb1194`다.

## 연구 근거

- 공개 파일의 SQ4 행은 `sq4-g8-a1s1-v1`이다. 이전 실험에서 첫 두 행의 5,440바이트를 받아 정수 피연산자 10,240개를 저자 디코더와 비교했고 모두 일치했다. 부호 벡터, 채널 스케일, 투영 출력은 그 실험의 검증 범위 밖이었다. [체크포인트 고정 리비전](https://huggingface.co/hif1000/Qwen3.8-27B-SQ4-GGUF/tree/a01e4cf8b4b79d77097ed66ba5e3ad6b63046c04) · [SQ 형식 계약](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/components/shifter-runtime/src/shifter/weights/adapters/sq/contract.py)
- `shq_dequantize_f32`는 정수 해독, BF16 스케일 적용, 역방향 signed H512를 수행해 원래 기저의 가중치를 반환한다. 이 가중치에 원래 입력을 곱하면 포크의 순방향 그래프와 독립적으로 검사할 수 있다. [C API](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/components/shifter-quant/include/shifter_quant/shifter_quant.h) · [CPU 구현](https://github.com/yufenghuang/shifter/blob/639bb69332431df6ae17f9398bf1805d311cc0bf/components/shifter-quant/src/core.cpp)
- 논문 부록 B의 A8 경로는 회전 결과의 BF16 반올림, 입력 스케일, 토큰별 INT8 양자화, INT32 누산 및 선택적 이상치 보정을 포함한다. 본 계획의 FP32 투영은 연산 순서를 검증한다. 논문의 SQ2/SHI2 4,096토큰 결과나 SQ4 전체 모델 처리량을 이 실험의 합격 기준으로 쓰지 않는다. [논문 §5–7 및 부록 B–C](https://arxiv.org/html/2611.33080v2)

## 수치 계약

입력 `X[T,K]`, 출력 `Y[T,R]`, `K=5120`, 전체 `R=17408`이다. GGUF 디렉터리의 가중치 차원은 `[K,R]`이고, 각 출력 행의 K축을 따라 블록이 연속한다. 대조 대상은 다음 네 텐서다.

| 접미사 | 디렉터리 타입과 차원 | 용도 |
|---|---|---|
| `.weight` | `0x7f020004 [5120,17408]` | 32개 코드당 17바이트, 행당 2,720바이트 |
| `.scale_out` | `BF16 [17408]` | 출력 행별 스케일 |
| `.scale_in` | `BF16 [5120,1]` | 이 투영의 입력 스케일 한 벌 |
| `.h512_signs` | `BF16 [5120,1]` | 각 원소는 정확히 +1 또는 -1 |

블록의 첫 16바이트에서 낮은 니블부터 signed 4-bit 값 `q`를 읽는다. 마지막 바이트에서 8개 열마다 하위부터 2-bit 상태 `s`를 꺼낸다. 정수 피연산자는 `(2*q + (s & 1)) * (1 << (s >> 1))`이다. C++에서는 음수 좌측 시프트를 피하도록 곱셈을 사용한다.

포크의 순방향 계산은 `Z = H512(X * signs) * scale_in`, `Y = (Z @ codes.T) * scale_out`이다. H512는 **연속한 512개 열마다** 독립적으로 적용하고 한 번만 `1/sqrt(512)`로 정규화한다. 저자 기준 출력은 `X @ dequantize_f32(view).T`이다. BF16 동반 텐서는 저장된 비트를 보존한다. 참조와 후보 모두 이 단계에서는 활성화 양자화를 수행하지 않는다.

## Global Constraints

- 첫 구현은 테스트 가능한 단일 투영 도구다. 체크포인트 전체 로딩, GGML 전역 타입 등록, SHI2 및 보호된 A8 추론은 각각 후속 범위다.
- 기본 테스트는 오프라인에서 합성 데이터로 실행한다. 실제 가중치와 대형 산출물은 로컬 임시 디렉터리에 둔다.
- 기존 Windows 공유 DLL Release 빌드를 사용한다. 빌드 병렬도는 물리 코어 수이며 현재 호스트는 `--parallel 8`이다. 각 커밋과 원격 푸시는 해당 작업의 승인 범위를 따른다.
- 실기기 검증 대상은 Ampere부터 Blackwell이다. 각 SM의 컴파일 성공, 실기기 수치 통과, 처리 시간은 별도 항목으로 기록한다.

## Review Focus

1. signed 니블, 그룹 순서, 마지막 블록 경계가 뒤바뀌면 정수 단계에서 잡는다(작업 1).
2. H512 경계나 부호 적용 순서가 잘못되면 서로 다른 블록의 단위 입력으로 잡는다(작업 1).
3. BF16 스케일의 축·바이트 순서와 출력 행 슬라이스가 틀리면 비균일 스케일과 첫·마지막 행으로 잡는다(작업 1–2).
4. 사설 타입 혼동, 짧은 페이로드, 잘못된 sign 또는 여러 입력 스케일 행이 들어오면 계산 전에 거부한다(작업 1–2).
5. CUDA 미탑재·CPU 대체 실행과 긴 입력의 누산 오차를 각각 실제 배치 장치 검사와 CPU/저자 이중 비교로 잡는다(작업 3).

## 파일 구성

| 경로 | 역할 |
|---|---|
| `tests/test-shifter-sq4.cpp` (신규) | 합성 사례, 패킹 해독, ggml 그래프, 참조 비교 및 선택적 실제 fixture 입력 |
| `tests/CMakeLists.txt` | 기존 `llama_build_and_test` 패턴으로 CPU 테스트 등록. CUDA 실행은 명시적으로 선택 |
| `gguf-py/examples/shifter_sq4_fixture.py` (신규) | 로컬 체크포인트에서 한 투영을 잘라 저자 기준 출력을 담은 표준 GGUF fixture 작성 |
| `gguf-py/tests/test_shifter_sq4_fixture.py` (신규) | 오프라인에서 디렉터리·범위·동반 텐서 검증 |

참고할 기존 코드: `gguf-py/gguf/gguf_reader.py`의 `skip_tensor_data=True`, `src/llama-impl.h`의 `llama_mul_mat_hadamard`, `src/llama-graph.cpp`의 `build_hadamard_input`. 검증 도구는 모델 로더에 연결하지 않고 같은 그래프 연산을 재사용한다.

## 작업 1. 오프라인 CPU 투영

**입출력 계약** — `test-shifter-sq4 --backend CPU`. 테스트 내부 `decode_sq4_row(const uint8_t * src, size_t bytes, int8_t * dst, size_t columns)`는 유효한 행만 해독한다. 그래프 입력은 FP32로 확장한 코드·스케일·부호·활성화이며 출력은 FP32 `[R,T]`(ggml 순서)다.

- [ ] `tests/test-shifter-sq4.cpp`와 CTest에 실패하는 합성 사례를 등록한다. 32개짜리 블록은 네 그룹의 상태가 각각 0, 1, 2, 3이며 각 그룹에 코드 -8과 7을 넣는다. 예상 극값 쌍은 각각 `(-16,14),(-15,15),(-32,28),(-30,30)`이다. 길이 16바이트인 블록은 거부한다.
- [ ] `K=1024, R=3`에서 입력 `e0, e511, e512, e1023`, 영벡터 및 비대칭 혼합 입력을 검사한다. 음양이 섞인 부호, 서로 다른 BF16 입력 스케일, 출력 스케일 세 개를 사용한다. 독립 정답은 정규화된 Sylvester 행렬의 원소 `(-1)^popcount(i & j)/sqrt(512)`로 계산한다. 다른 블록의 계수는 0이다. 잘못된 부호 0을 거부한다.
- [ ] `cmake --build build --target test-shifter-sq4 --parallel 8` 뒤 `ctest --test-dir build -R '^test-shifter-sq4$' --output-on-failure`에서 기대 결과와 실패 위치를 확인한다.
- [ ] 같은 파일에서 행 디코더와 순방향 그래프를 완성한다. 수치 계약 순서로 `ggml_mul`, 기존 Hadamard 헬퍼, `ggml_mul_mat`, 출력 스케일 곱을 적용한다. 행렬은 한 번만 정규화한다. 정수 비교는 완전 일치, CPU 합성 출력은 `abs(y-ref) <= 1e-5 + 1e-5*abs(ref)`를 초기 합격 기준으로 쓴다.
- [ ] 같은 CTest를 통과시키고 코드 및 그래프를 첫 리뷰 단위로 남긴다.

## 작업 2. 공개 체크포인트와 독립 기준 출력

**입출력 계약** — `python gguf-py/examples/shifter_sq4_fixture.py MODEL.gguf --row-start N --rows R --tokens T --output FILE.gguf`. `MODEL.gguf`는 위 리비전의 완전한 로컬 파일이다. 기존 12 MiB 디렉터리 샘플만으로는 가중치를 읽을 수 없다. 저자 Python 바인딩은 선택적 fixture 생성 환경에서 고정 커밋으로 빌드한다.

- [ ] `test_shifter_sq4_fixture.py`에서 `read_gate_rows(path, row_start, rows)` 테스트를 먼저 작성한다. 서로 다른 세 행 중 가운데 행의 원시 바이트·출력 스케일만 선택되고 입력 스케일과 부호는 전부 보존돼야 한다. 음수·범위 초과, 잘린 데이터, 타입 ID 불일치, BF16 동반 텐서 누락과 입력 스케일 행 수 2를 각각 `ValueError`로 검사한다. `python -m pytest -q gguf-py/tests/test_shifter_sq4_fixture.py`에서 실패를 확인한다.
- [ ] 위 함수에서 `GGUFReader(path, skip_tensor_data=True)`의 디렉터리와 파일 길이로 각 범위를 검증한다. 스키마 `shifter-ggml-0.1`, 프로필 `qwen35-dense-sq`, 대상 이름과 타입을 확인한다. 전체 문맥을 알 수 없는 다른 프로필과 행 도메인은 거부한다. 선택한 행의 packed payload와 해당 동반 텐서만 읽는다.
- [ ] 출력 fixture는 표준 GGUF 텐서 `packed`(I8, 비트 보존), `scale_in`, `scale_out`, `signs`(원래 BF16의 정확한 FP32 값), `x`, `expected`(F32)를 쓴다. NumPy 순서는 각각 `[R,17*K/32], [K], [R], [K], [T,K], [T,R]`다. 입력은 `np.random.default_rng(261133080).standard_normal((T,K), dtype=np.float32)`로 고정한다. 체크포인트 리비전, 저자 코드 SHA, 행 시작값을 메타데이터에 담는다.
- [ ] 저자의 `QuantizedTensor`를 `sq4-g8-a1s1-v1`, 행 구간 `[0,R)`, 입력 스케일 인덱스 0으로 구성하고 `validate()`를 호출한다. `dequantize(np.float32)`로 복원한 행과 원본 입력을 FP64로 내적한 뒤 FP32로 저장한다. 최대 128행씩 처리해 전체 FP32 가중치 상주를 피한다. 포크 디코더의 출력을 정답으로 사용하지 않는다.
- [ ] 작업 1 실행기에 `--fixture FILE.gguf`를 추가한다. 행 `0:2`, 마지막 두 행, 전체 17,408행에서 `T=1,8`을 비교한다. 전체 투영은 연속된 128행 조각으로 실행해도 된다. 각 원소의 초기 판정은 `abs(y-ref) <= 3e-4 + 3e-4*abs(ref)`로 고정한다. 실패 시 최악의 토큰·출력 행, 최대 절대 오차, RMSE 및 유한성 여부를 기록하고 해당 조각을 보존한다. 임계값을 바꾸기 전에 원인을 확인한다.
- [ ] 오프라인 pytest, CPU CTest 및 실제 fixture 비교를 실행한다. 전체 행 커버리지와 두 배치 크기가 확인되면 두 번째 리뷰 단위가 완료된다.

## 작업 3. 기존 CUDA 경로의 정확도와 시간 측정

**입출력 계약** — 작업 1–2의 동일 실행기와 fixture에 `--backend CUDA0`을 지정한다. 이 모드는 같은 입력의 CPU 결과도 계산해 저자 기준과 함께 대조한다. 생성기의 `--include-reference-weight`는 `reference_weight`(F32, NumPy `[R,K]`)를 추가한다. 실행기의 `--bench`는 이 텐서를 요구하고 같은 백엔드에서 원래 기저의 F32 가중치 내적을 추가 측정한다.

- [ ] 명시적으로 요청한 장치가 없으면 장치 이름과 함께 실패하는 테스트를 추가한다. CPU 전용 환경에서는 CPU CTest가 계속 통과해야 한다.
- [ ] `ggml_backend_load_all`로 등록한 장치 중 요청한 백엔드를 선택하고 그래프·버퍼를 그 장치에 할당한다. 요청 연산의 지원 여부와 실제 장치 이름을 기록한다. 그래프 출력이 저자 및 CPU 값과 모두 작업 2의 오차 조건을 만족하는지 확인한다. 실패 시 코드, 회전 결과, 스케일 적용 후 입력, 최종 출력 순서로 비교한다.
- [ ] Windows 공유 빌드에서 `build/bin/test-shifter-sq4.exe --backend CUDA0 --fixture FILE.gguf`를 실행한다. SM 80/86(Ampere), 89(Ada), 90(Hopper), 100/120(Blackwell)별로 빌드 타깃과 실기기 결과를 기록한다. 현재 로컬 실기기는 RTX 5060 Laptop(SM 120)이다. 미보유 장치는 실측 대기로 표시한다.
- [ ] 동일한 GPU·행 수·입력에서 `T=1,128,4096`의 투영 시간을 각각 측정한다. 5회 준비 실행 후 20회 측정하고 동기화한 중앙값(ms)을 기록한다. 데이터 읽기, 가중치 디코딩·업로드, 그래프 준비, 반복 실행을 분리한다. 전체 17,408행을 한 번에 실행한 경우와 메모리 때문에 잘라 실행한 경우를 명시한다. 이 그래프는 디코딩한 가중치를 사용하므로 결과 단위는 선형층 지연시간이다.
- [ ] GPU·드라이버·CUDA·SM, `T,R,K`, 검증 행 수, 최대 절대 오차/RMSE, 기준 및 후보의 측정값을 함께 검토한다. 검증한 범위만 세 번째 리뷰 단위로 남긴다.

구현 후 첫 두 행을 재현하는 명령이다. PowerShell에서 `$model`은 고정 리비전의 GGUF 파일 경로로 설정한다. fixture 생성 환경에는 저장소의 gguf-py 및 위 리비전의 `shifter_quant`가 설치돼 있어야 한다.

```powershell
$fixture = Join-Path $env:TEMP 'sq4-gate-r0-2-t8.gguf'
python gguf-py/examples/shifter_sq4_fixture.py $model --source-revision a01e4cf8b4b79d77097ed66ba5e3ad6b63046c04 --row-start 0 --rows 2 --tokens 8 --output $fixture
cmake --build build --target test-shifter-sq4 --parallel 8
build/bin/test-shifter-sq4.exe --backend CPU --fixture $fixture
$env:NVIDIA_TF32_OVERRIDE = '0'
build/bin/test-shifter-sq4.exe --backend CUDA0 --fixture $fixture
```

합격 출력에는 백엔드, `T=8, R=2, K=5120`, 비교한 출력 16개, 최대 절대 오차, RMSE가 표시되고 종료 코드는 0이어야 한다. 벤치마크를 켜지 않은 실행에는 타이밍 합격선을 두지 않는다.

## 다음 설계 결정

CPU와 실기기 CUDA가 같은 데이터에서 통과하면, 실제 체크포인트의 `protected-a8` 정책을 대상으로 별도 계획을 작성한다. 저자 구현의 BF16 반올림 경계, 토큰별 스케일·이상치 선택·보정, INT32 누산을 각각 검증한 뒤 packed SQ4를 직접 읽는 CUDA 커널과 비교한다. 전체 모델 로더 및 SHI2는 그 결과를 본 뒤 설계한다.

## 구현 및 검증 기록 (2026-12-02)

위에 고정한 체크포인트와 Shifter 소스 리비전을 사용했다. 디렉터리 및 선택한 gate의 전체 payload와 동반 텐서를 HTTP 206 범위 읽기로 검증용 로컬 파일에 복원했다. 다른 층의 가중치는 이번 측정에 쓰이지 않았다. 저자의 `core.cpp`로 빌드한 CPU 라이브러리와 같은 커밋의 Python 바인딩으로 원래 기저의 가중치를 계산했다.

기본 CUDA 행렬곱을 사용한 첫 시도에서는 첫 두 행과 8토큰의 16개 출력 중 1개가 허용 오차를 넘었다. 최종 검증기는 CUDA에서 기존 `ggml_out_prod`의 SGEMM 경로로 내적을 실행한다. 프로세스를 시작하기 전에 `NVIDIA_TF32_OVERRIDE=0`을 설정한다. 이 설정과 가중치 전치는 검증기에만 적용한다. 허용 오차는 계획의 값을 유지했다.

전체 17,408행, 입력 폭 5,120, RTX 5060 Laptop 8 GiB, 드라이버 621.24, CUDA 13.5, Release 공유 DLL 빌드에서 측정했다. 타이밍은 5회 준비 실행 후 동기화한 20회의 중앙값이다. 읽기·정수 해독·전치·업로드와 그래프 준비 시간은 반복 실행 시간에서 제외했다.

| 입력 토큰 | CUDA 확장 SQ4 (ms) | CUDA 원래 기저 F32 (ms) | CUDA/저자 최대 절대 오차 | CPU/저자 최대 절대 오차 |
|---:|---:|---:|---:|---:|
| 1 | 1.327 | 1.311 | 1.37e-6 | 5.96e-7 |
| 128 | 3.777 | 3.782 | 6.68e-6 | 2.21e-6 |
| 4096 | 105.599 | 103.108 | 1.86e-5 | 2.62e-6 |

첫 두 행, 마지막 두 행, 전체 행에 대해 T=1,8 비교를 통과했다. T=4096은 전체 출력 71,303,168개 중 허용 오차 위반이 0건이었고, CUDA/저자 RMSE는 9.05e-7이었다. Python 테스트 24개, CPU CTest 및 미탑재 장치 거부 CTest가 통과했다. FWHT, 원소별 곱, SGEMM을 호출하는 CUDA 소스 3개에서 SM 80, 86, 89, 90, 100, 120용 cubin을 확인했다. 실제 장치 검증 범위는 SM 120이다.

## protected-a8 단일 gate 검증 (2026-12-02)

`test-shifter-sq4 --protected-a8`은 C++ CPU에서 packed SQ4 행을 해독하고 토큰별 A8 코드와 이상치를 만든다. 각 출력 행에 INT32 내적, 이상치 보정, 출력 행 스케일, BF16 저장을 적용한다. 비교 기준은 같은 리비전의 저자 CUDA 구현이다. 별도 fixture 생성기가 저자의 회전 및 양자화 커널, 단일 gate의 INT8 BLAS 곱과 보정 커널을 실행해 중간값과 SiLU 이전 출력을 저장한다. gate/up 결합과 전체 모델 추론은 이 실행 경로의 범위 밖이다.

위 체크포인트와 저자 소스를 사용한다. x64 Visual Studio Developer PowerShell에서 `$shifter`는 저자 소스 체크아웃, `$model`은 GGUF 모델 파일이다. 다음은 SM 120과 물리 코어 8개인 검증 장치의 명령이다.

```powershell
$inc = Join-Path $shifter 'components/shifter-quant/include'
$oracle = Join-Path $env:TEMP 'shifter-a8-reference.dll'
$fixture = Join-Path $env:TEMP 'shifter-gate-a8-t128.gguf'
nvcc --threads 8 -std=c++20 -arch=sm_120 --shared "-I$inc" -Xcompiler "/MD /EHsc /utf-8 /Zc:preprocessor" tests/shifter-a8-reference.cu -o $oracle -lcublas -lcublasLt
python gguf-py/examples/shifter_sq4_fixture.py $model --rows 17408 --tokens 128 --source-revision a01e4cf8b4b79d77097ed66ba5e3ad6b63046c04 --a8-reference $oracle --output $fixture
cmake --build build --target test-shifter-sq4 --parallel 8
build/bin/test-shifter-sq4.exe --protected-a8 --fixture $fixture
```

전체 17,408행에서 고정 시드 261133080의 정규분포 입력 T=1,8,128을 검증했다. 세 입력의 공통 앞부분은 같다. 세 실행 모두 이상치가 0개였다. 별도의 T=5 입력에서는 보정 전 활성값을 정하고 입력 채널 스케일과 signed H512를 역으로 적용해 입력을 생성했다. 영벡터, 단일 피크, 32개 피크, 40개 피크 중 하나를 크게 한 경우, 혼합 부호 입력 순으로 보호된 이상치는 각각 0, 1, 32, 1, 0개였다. 외부 활성값은 `--input FILE.npy`로 지정하며 dtype은 float32, 차원은 [T,5120]이다.

네 실행 모두 INT8 코드, 토큰 스케일, 이상치 개수와 유효 인덱스 및 값, INT32 누산, 보정 후 FP32 및 저장 BF16의 불일치는 0개였다. T=128은 코드 655,360개와 출력 2,228,224개를 비교했다. CUDA 기준 생성기의 cubin을 SM 80/86/89/90/100/120에서 확인했고, 실행 장치는 RTX 5060 Laptop(SM 120)이었다.

아래의 기존 FP32 기준은 동일 SQ4 가중치를 저자 구현으로 원래 기저에 복원한 뒤 원래 입력으로 계산한 선형층 출력이다. 상대 L2는 오차의 L2 노름을 표에 명시한 기준 출력의 L2 노름으로 나눈 값이다.

| T=128 비교 대상 | 기준 출력 | 최대 절대 오차 | RMSE | 상대 L2 |
|---|---|---:|---:|---:|
| 입력 및 회전을 BF16 반올림한 뒤 정밀 내적 | 기존 FP32 | 0.01079094 | 0.00170239 | 0.23472% |
| protected-a8의 FP32 출력 | 같은 BF16 입력 및 회전 후 정밀 내적 | 0.05202478 | 0.00634701 | 0.87510% |
| protected-a8의 FP32 출력 | 기존 FP32 | 0.05581701 | 0.00656814 | 0.90559% |
| protected-a8의 BF16 저장값 | 기존 FP32 | 0.05479860 | 0.00667726 | 0.92064% |

## packed SQ4 Native CUDA 단일 gate (2026-12-02)

`examples/shifter-sq4/shifter-sq4.cu`는 BF16 입력에서 H512 회전과 protected-a8 양자화를 수행한다. Decode는 17바이트 블록에서 정수 피연산자를 레지스터로 풀어 DP4A 내적에 쓴다. Prefill은 64행 x 128채널 타일만 공유 메모리에서 풀고 INT8 Tensor Core 내적을 수행한다. 두 경로 모두 원본 packed 행에서 이상치 보정에 필요한 가중치를 읽는다. 가중치 본체는 GPU에 47,349,760바이트로 상주한다. 비교한 저자 단일 gate BLAS 경로는 미리 확장한 S8 가중치 89,128,960바이트를 사용한다.

### 실제 프롬프트 입력

고정 체크포인트의 내장 토크나이저로 항해 전시를 설명하는 영어 프롬프트를 토큰화했다. 필요한 임베딩 행과 첫 블록의 SQ5 가중치를 저자 코덱으로 복원해 llama.cpp CPU에서 선행 연산을 실행했다. `attn_post_norm-0` 콜백에서 첫 128토큰과 같은 문맥의 129번째 토큰(279, ` the`) 입력을 각각 저장했다. 129토큰을 한 번에 처리한 대조 실행에서 처음 128행은 일치했고 마지막 행의 최대 절대 차이는 1.67e-6이었다. 저자 CUDA와 Native CUDA는 같은 캡처를 BF16으로 반올림해 받았다. 검증 범위는 이 지점에서 SiLU 직전 단일 gate 저장값까지다.

| 활성값 파일 | 차원 | SHA-256 |
|---|---|---|
| prompt-decode.npy | [1, 5120] | c61e2e43595109df09aa4aa49aad0e2c7cbf8d87417d1fa81685ce5535ee6e5a |
| prompt-prefill.npy | [128, 5120] | 930fc846dca630e52a74a05b8c74ad3976812a1f054a4f3d7a10d2afcafc1092 |

출력 전체 17,408행에서 INT8 코드, 토큰 스케일, 이상치 개수, INT32 누산, FP32 출력과 BF16 저장값의 비트 불일치는 0개였다. 실제 프롬프트에서는 보호된 이상치가 0개였다. 5토큰 스트레스 입력의 유효 이상치 34개는 저자와 인덱스 및 보정값까지 일치했다. 기존 FP32 기준 대비 BF16 저장값의 상대 L2 오차는 decode 0.6666%, prefill 0.6440%였다.

### 로컬 성능

RTX 5060 Laptop, CUDA 13.5, 드라이버 621.24에서 가중치와 입력을 GPU에 올린 후 양자화부터 BF16 저장까지 측정했다. 각 실행은 준비 5회, CUDA 이벤트 20회의 중앙값이다. 실행 순서를 바꿔 3회 비교하고 표에 세 중앙값의 중앙값을 기록했다. 입력 캡처, 가중치 준비, 업로드, 중간값 다운로드는 측정 구간 밖이다.

| 작업 | Native packed SQ4 (ms) | 저자 expanded S8 (ms) | Native / 저자 지연시간 |
|---|---:|---:|---:|
| Decode, T=1 | 0.209968 | 0.355472 | 0.591 |
| Prefill, T=128 | 1.301456 | 0.416896 | 3.122 |

세 번의 실행별 중앙값은 decode에서 Native 0.215600, 0.173232, 0.209968 ms와 저자 0.355472, 0.296976, 0.362096 ms였다. Prefill에서는 Native 1.301456, 1.348160, 1.299296 ms와 저자 0.369456, 0.423872, 0.416896 ms였다.

SM 80, 86, 89, 90, 100, 120용 커널 cubin을 확인했다. 실기기 검증은 SM 120에서 수행했다. CUDA 도구를 설정한 뒤 위의 저자 DLL을 다시 빌드하고 다음과 같이 재현한다. `$capture`는 위의 두 NPY 파일이 있는 디렉터리다.

```powershell
cmake --build build --target test-shifter-sq4 --parallel 8
foreach ($case in 'decode', 'prefill') {
    $tokens = if ($case -eq 'decode') { 1 } else { 128 }
    $fixture = Join-Path $env:TEMP "prompt-$case.gguf"
    python gguf-py/examples/shifter_sq4_fixture.py $model --source-revision a01e4cf8b4b79d77097ed66ba5e3ad6b63046c04 --rows 17408 --tokens $tokens --input "$capture/prompt-$case.npy" --a8-reference $oracle --bench-a8-reference --output $fixture
    build/bin/test-shifter-sq4.exe --backend CUDA0 --protected-a8 --fixture $fixture --bench
}
ctest --test-dir build -R test-shifter-sq4 --output-on-failure
```

CUDA 빌드의 Shifter CTest 3개와 CPU 전용 빌드의 2개, gguf-py 테스트 27개가 통과했다. 오프라인 CUDA 테스트는 49토큰과 3행으로 32토큰 타일, 16토큰 타일, 마지막 1토큰과 행 경계를 함께 검사한다. 전체 CTest에서는 Python 환경을 지정해 재실행한 결과까지 합산해 72개 중 70개가 통과했다. 남은 실패는 `test-moe-fused-silu-stock`의 체크섬과 `test-quant-type-selection`의 모델별 타입 스냅샷이다. 로컬 Compute Sanitizer는 첫 CUDA API를 계측하기 전에 종료되어 메모리 검사 결과가 없다.

### 128토큰 prefill 최적화 재측정

위와 동일한 NPY, 가중치, GPU를 사용했다. Nsight Systems의 CUDA 타임라인에서 기존 Native 커널 시간의 97.0%가 투영에 쓰였다. 기존 커널은 32토큰 타일마다 같은 SQ4 행을 다시 해독했다. 새 커널은 128토큰당 한 번 해독한다. 한 워프에서 네 lane이 연속한 17바이트 블록 네 개를 32비트 워드 17개로 읽고, 정수 가중치를 레지스터에서 `mma.sync.m16n8k32`에 전달한다. 같은 블록의 워프들은 공유 메모리에 올린 A8 코드를 재사용한다. 출력은 이 공유 메모리를 32토큰씩 재사용해 기록하므로 가중치 확장 버퍼나 추가 전역 작업 공간이 필요하지 않다.

| T=128의 GPU 연산 | 최적화 전 중앙값 | 최적화 후 중앙값 |
|---|---:|---:|
| A8 양자화 | 40.302 us | 39.855 us |
| SQ4 투영과 BF16 저장 | 1,280.807 us | 485.458 us |

각 프로파일에서 준비 실행과 중간값 캡처를 제외한 20회를 집계했다. 같은 프롬프트에서 저자 경로의 80회 프로파일 중앙값은 양자화 14.656 us, 확장 S8 GEMM 296.551 us, 보정과 저장 20.784 us였다. 하드웨어 카운터는 `ERR_NVGPUCTRPERM`으로 수집할 수 없었다.

아래 수치는 프로파일러를 끄고 세 구현의 여섯 실행 순서를 두 번씩 사용한 결과다. 각 실행은 CUDA 이벤트 준비 5회와 측정 20회를 사용했다. 표는 실행별 중앙값 12개의 중앙값이다.

| 단일 gate | 변경 전 packed | 변경 후 packed | 저자 expanded S8 |
|---|---:|---:|---:|
| Decode T=1 | 0.207728 ms | 0.207376 ms | 0.357352 ms |
| Prefill T=128 | 1.339392 ms | 0.538960 ms | 0.414184 ms |

Prefill은 12회 모두 개선됐다. 실행별 중앙값을 사용한 두 독립 측정 세트에서도 각각 2.51배, 2.41배 빨랐다. Decode의 SM 120 양자화 및 내적 기계어는 변경 전후 동일했다.

실제 프롬프트의 INT8 코드, 스케일, 이상치 수, INT32 누산, 최종 FP32와 BF16 저장값은 모두 저자와 비트 단위로 일치했다. 추가로 기존 5토큰 이상치 입력을 61회 반복해 T=305, R=256 fixture를 저자 CUDA에서 다시 생성했다. 128토큰 타일 두 개와 32, 16, 1토큰 나머지를 한 호출에서 처리했고, 이상치 2,074개의 유효 인덱스와 값, 정수 누산 및 출력 78,080개가 모두 일치했다. 오프라인 CTest에는 T=177, R=3을 사용해 마지막 행 타일까지 검사한다. Shifter CTest 3개가 통과했고 SM 80/86/89/90/100/120 cubin을 포함한 실행 파일도 SM 120에서 검증했다.
