#include "ggml-cpp.h"
#include "../src/llama-impl.h"
#include "shifter-a8.h"

#ifdef SHIFTER_SQ4_CUDA
#include "shifter-sq4.cuh"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static void decode_sq4_row(const uint8_t * src, size_t bytes, int8_t * dst, size_t columns) {
    if (!columns || columns % 32 || bytes != columns / 32 * 17) {
        throw std::invalid_argument("invalid SQ4 row size");
    }
    for (size_t col = 0; col < columns; col += 32, src += 17) {
        for (int i = 0; i < 32; ++i) {
            const int nibble = (src[i/2] >> (4*(i%2))) & 15;
            const int q = (nibble ^ 8) - 8;
            const int state = (src[16] >> (2*(i/8))) & 3;
            dst[col + i] = (2*q + (state & 1)) * (1 << (state >> 1));
        }
    }
}

static void test_block() {
    uint8_t block[17];
    std::fill_n(block, 16, 0x78);
    block[16] = 0xe4;
    int8_t dst[32];
    decode_sq4_row(block, sizeof(block), dst, 32);
    const int pairs[4][2] = {{-16, 14}, {-15, 15}, {-32, 28}, {-30, 30}};
    for (int i = 0; i < 32; ++i) {
        require(dst[i] == pairs[i / 8][i % 2], "incorrect SQ4 group or nibble order");
    }
    const uint8_t pattern[] = {0x98, 0xba, 0xdc, 0xfe, 0x10, 0x32, 0x54, 0x76};
    std::copy_n(pattern, 8, block);
    std::copy_n(pattern, 8, block + 8);
    decode_sq4_row(block, sizeof(block), dst, 32);
    const int8_t expected[] = {
        -16, -14, -12, -10, -8, -6, -4, -2, 1, 3, 5, 7, 9, 11, 13, 15,
        -32, -28, -24, -20, -16, -12, -8, -4, 2, 6, 10, 14, 18, 22, 26, 30,
    };
    require(std::equal(dst, dst + 32, expected), "incorrect SQ4 packed byte order");
    try {
        decode_sq4_row(block, 16, dst, 32);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("accepted incomplete block");
}

struct projection {
    size_t k, rows, tokens;
    std::vector<uint8_t> packed;
    std::vector<float> scale_in, scale_out, signs, x, expected, reference_weight;
};

static int hadamard_sign(unsigned i, unsigned j) {
    unsigned bits = i & j;
    int sign = 1;
    while (bits) {
        sign = -sign;
        bits &= bits - 1;
    }
    return sign;
}

static projection synthetic() {
    projection p{1024, 3, 6, {}, {}, {}, {}, {}, {}, {}};
    p.packed.resize(p.rows * p.k/32 * 17);
    for (size_t i = 0; i < p.packed.size(); ++i) {
        p.packed[i] = uint8_t(i*37 + 11);
    }
    p.scale_in.resize(p.k);
    p.signs.resize(p.k);
    for (size_t i = 0; i < p.k; ++i) {
        p.scale_in[i] = float(i%5 + 1)/16;
        p.signs[i] = i%3 == 0 ? -1.f : 1.f;
    }
    p.scale_out = {0.25f, 0.5f, 0.125f};
    p.x.resize(p.k*p.tokens);
    const size_t indices[] = {0, 511, 512, 1023};
    for (size_t i = 0; i < 4; ++i) {
        p.x[i*p.k + indices[i]] = 1;
    }
    p.x[5*p.k + 7] = 0.5f;
    p.x[5*p.k + 545] = -0.25f;
    p.expected.resize(p.rows*p.tokens);
    const size_t stride = p.k/32*17;
    std::vector<int8_t> codes(p.k);
    for (size_t r = 0; r < p.rows; ++r) {
        decode_sq4_row(p.packed.data() + r*stride, stride, codes.data(), p.k);
        for (size_t t = 0; t < p.tokens; ++t) {
            double sum = 0;
            for (size_t i = 0; i < p.k; ++i) {
                if (p.x[t*p.k + i] == 0) {
                    continue;
                }
                for (size_t j = i/512*512; j < (i/512 + 1)*512; ++j) {
                    sum += p.x[t*p.k + i]*p.signs[i]*hadamard_sign(i%512, j%512)*p.scale_in[j]*codes[j];
                }
            }
            p.expected[t*p.rows + r] = float(sum*p.scale_out[r]/std::sqrt(512.0));
        }
    }
    return p;
}

using probe_clock = std::chrono::steady_clock;

static double elapsed_ms(probe_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(probe_clock::now() - start).count();
}

static std::vector<float> run_graph(ggml_backend_t backend, const projection & p, bool baseline, bool bench) {
    auto start = probe_clock::now();
    ggml_context_ptr ctx(ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true}));
    require(ctx != nullptr, "graph context allocation failed");
    auto matrix = [&](size_t width, size_t height) { return ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, height); };
    auto * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    auto * x = matrix(p.k, p.tokens);
    const bool cuda = std::string(ggml_backend_name(backend)).find("CUDA") == 0;
    auto * w = cuda ? matrix(p.rows, p.k) : matrix(p.k, p.rows);
    ggml_tensor * signs = nullptr, * rot = nullptr, * si = nullptr, * so = nullptr;
    auto * z = x;
    if (!baseline) {
        signs = matrix(p.k, 1);
        si = matrix(p.k, 1);
        so = matrix(p.rows, 1);
        rot = matrix(512, 512);
        z = llama_mul_mat_hadamard(ctx.get(), ggml_mul(ctx.get(), z, signs), rot);
        z = ggml_mul(ctx.get(), z, si);
    }
    // CUDA OUT_PROD uses SGEMM. The default MUL_MAT kernels can narrow FP32 operands.
    auto * out = cuda ? ggml_out_prod(ctx.get(), w, ggml_transpose(ctx.get(), z)) : ggml_mul_mat(ctx.get(), w, z);
    if (!baseline) {
        out = ggml_mul(ctx.get(), out, so);
    }
    ggml_build_forward_expand(graph, out);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        require(ggml_backend_supports_op(backend, node), ggml_op_name(node->op));
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    require(buffer != nullptr, "backend allocation failed");
    const double setup_ms = elapsed_ms(start);
    start = probe_clock::now();
    std::vector<float> weights;
    if (!baseline) {
        weights.resize(p.rows*p.k);
        std::vector<int8_t> row(p.k);
        const size_t stride = p.k/32*17;
        for (size_t r = 0; r < p.rows; ++r) {
            decode_sq4_row(p.packed.data() + stride*r, stride, row.data(), p.k);
            std::copy(row.begin(), row.end(), weights.begin() + r*p.k);
        }
    }
    const double decode_ms = elapsed_ms(start);
    start = probe_clock::now();
    auto upload = [](ggml_tensor * tensor, const std::vector<float> & data) {
        require(data.size() == size_t(ggml_nelements(tensor)), "invalid upload size");
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    };
    const auto & source = baseline ? p.reference_weight : weights;
    std::vector<float> transposed, h;
    if (cuda) {
        transposed.resize(source.size());
        for (size_t r = 0; r < p.rows; ++r) {
            for (size_t col = 0; col < p.k; ++col) {
                transposed[col*p.rows+r] = source[r*p.k+col];
            }
        }
    }
    if (!baseline) {
        h.resize(512*512);
        for (int i = 0; i < 512; ++i) {
            for (int j = 0; j < 512; ++j) {
                h[i*512+j] = hadamard_sign(i,j)/std::sqrt(512.f);
            }
        }
    }
    const double layout_ms = elapsed_ms(start);
    start = probe_clock::now();
    upload(x, p.x);
    upload(w, cuda ? transposed : source);
    if (!baseline) {
        upload(rot, h);
        upload(signs, p.signs);
        upload(si, p.scale_in);
        upload(so, p.scale_out);
    }
    ggml_backend_synchronize(backend);
    const double upload_ms = elapsed_ms(start);
    std::vector<double> times;
    for (int i = 0; i < (bench ? 25 : 1); ++i) {
        start = probe_clock::now();
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph compute failed");
        ggml_backend_synchronize(backend);
        if (i >= 5) {
            times.push_back(elapsed_ms(start));
        }
    }
    if (bench) {
        std::sort(times.begin(), times.end());
        printf("%s %s setup_ms=%.3f decode_ms=%.3f layout_ms=%.3f upload_ms=%.3f median_ms=%.3f\n",
               ggml_backend_name(backend), baseline ? "original-basis" : "SQ4-expanded",
               setup_ms, decode_ms, layout_ms, upload_ms, (times[9]+times[10])/2);
    }
    std::vector<float> y(p.rows*p.tokens);
    ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
    return y;
}

static void compare(const char * label, const projection & p, const std::vector<float> & y,
                    const std::vector<float> & ref, double tol) {
    double worst = 0, sum = 0;
    size_t index = 0, failures = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        require(std::isfinite(y[i]) && std::isfinite(ref[i]), "nonfinite result");
        const double d = std::abs(double(y[i]) - ref[i]);
        sum += d*d;
        failures += d > tol + tol*std::abs(ref[i]);
        if (d > worst) {
            worst = d;
            index = i;
        }
    }
    printf("%s T=%zu R=%zu K=%zu outputs=%zu max_abs=%.8g rmse=%.8g worst=(%zu,%zu) failures=%zu\n",
           label, p.tokens, p.rows, p.k, y.size(), worst, std::sqrt(sum/y.size()), index/p.rows, index%p.rows, failures);
    require(failures == 0, "projection tolerance exceeded");
}

struct a8_trace {
    std::vector<int8_t> codes;
    std::vector<float> scales, values, output, stored;
    std::vector<int32_t> counts, columns, accum;
};

template<class T>
static std::vector<T> read_array(ggml_context * ctx, const std::string & name, ggml_type type, size_t width, size_t height) {
    auto * t = ggml_get_tensor(ctx, name.c_str());
    require(t && t->type == type && size_t(t->ne[0]) == width && size_t(t->ne[1]) == height &&
            t->ne[2] == 1 && t->ne[3] == 1, name.c_str());
    const auto * data = static_cast<const T *>(t->data);
    return {data, data + ggml_nelements(t)};
}

static a8_trace read_a8_trace(ggml_context * ctx, const std::string & prefix, size_t k, size_t rows, size_t tokens,
                              size_t groups = 1) {
    a8_trace a;
    a.codes = read_array<int8_t>(ctx, prefix+"codes", GGML_TYPE_I8, k, tokens);
    a.scales = read_array<float>(ctx, prefix+"scales", GGML_TYPE_F32, tokens*groups, 1);
    a.counts = read_array<int32_t>(ctx, prefix+"counts", GGML_TYPE_I32, tokens*groups, 1);
    a.columns = read_array<int32_t>(ctx, prefix+"columns", GGML_TYPE_I32, 32, tokens*groups);
    a.values = read_array<float>(ctx, prefix+"values", GGML_TYPE_F32, 32, tokens*groups);
    if (groups == 1) {
        a.accum = read_array<int32_t>(ctx, prefix+"accum", GGML_TYPE_I32, rows, tokens);
    } else {
        a.accum = read_array<int32_t>(ctx, prefix+"accum", GGML_TYPE_I32, groups, rows);
    }
    a.output = read_array<float>(ctx, prefix+"output", GGML_TYPE_F32, rows, tokens);
    require(std::all_of(a.scales.begin(), a.scales.end(), [](float f) { return std::isfinite(f); }), "nonfinite A8 scale");
    require(std::all_of(a.output.begin(), a.output.end(), [](float f) { return std::isfinite(f); }), "nonfinite A8 output");
    return a;
}

static projection load_fixture(const char * path, bool bench, a8_trace * trace) {
    ggml_context * raw = nullptr;
    gguf_context_ptr file(gguf_init_from_file(path, {false, &raw}));
    ggml_context_ptr ctx(raw);
    require(file && ctx, "could not read GGUF fixture");
    auto tensor = [&](const char * name, ggml_type type) {
        ggml_tensor * t = ggml_get_tensor(ctx.get(), name);
        if (!t || t->type != type || t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] != 1 || t->ne[3] != 1) {
            throw std::invalid_argument(std::string("invalid fixture tensor: ") + name);
        }
        return t;
    };
    auto * x = tensor("x", GGML_TYPE_F32);
    auto * packed = tensor("packed", GGML_TYPE_I8);
    projection p{size_t(x->ne[0]), size_t(packed->ne[1]), size_t(x->ne[1]), {}, {}, {}, {}, {}, {}, {}};
    require(p.k % 512 == 0 && size_t(packed->ne[0]) == p.k/32*17, "incorrect packed geometry");
    auto floats = [&](const char * name, size_t width, size_t height) {
        auto * t = tensor(name, GGML_TYPE_F32);
        require(size_t(t->ne[0]) == width && size_t(t->ne[1]) == height, name);
        const float * data = ggml_get_data_f32(t);
        require(std::all_of(data, data + ggml_nelements(t), [](float f) { return std::isfinite(f); }), name);
        return std::vector<float>(data, data + ggml_nelements(t));
    };
    const auto * codes = static_cast<const uint8_t *>(packed->data);
    p.packed.assign(codes, codes + ggml_nbytes(packed));
    p.scale_in = floats("scale_in", p.k, 1);
    p.scale_out = floats("scale_out", p.rows, 1);
    p.signs = floats("signs", p.k, 1);
    require(std::all_of(p.signs.begin(), p.signs.end(), [](float f) { return std::abs(f) == 1; }), "invalid signs");
    p.x = floats("x", p.k, p.tokens);
    p.expected = floats("expected", p.rows, p.tokens);
    if (bench) {
        p.reference_weight = floats("reference_weight", p.k, p.rows);
    }
    if (trace) {
        *trace = read_a8_trace(ctx.get(), "a8.", p.k, p.rows, p.tokens);
        trace->stored = floats("a8.stored", p.rows, p.tokens);
        require(std::all_of(trace->stored.begin(), trace->stored.end(), [](float f) { return f == shifter_a8::bf16(f); }),
                "a8.stored contains a value not representable in BF16");
    }
    return p;
}

static void test_protection() {
    constexpr size_t k = 5120;
    std::vector<float> x(k, 0.f), unit(k, 1.f);
    const std::vector<int8_t> w(k, 1);
    auto prepare = [&] { return shifter_a8::prepare(x.data(), unit.data(), unit.data(), k); };
    auto a = prepare();
    require(a.columns.empty() && a.scale == 1e-30f && shifter_a8::project_row(a, w.data(), 1).output == 0,
            "nonzero result on zero input");
    x.assign(k, 1.f);
    a = prepare();
    require(a.columns.size() == 10 && shifter_a8::project_row(a, w.data(), 1).accum == 0, "outliers entered dense dot");
    for (int i = 0; i < 10; ++i) {
        require(a.columns[i] == 512*i && a.values[i] == shifter_a8::bf16(std::sqrt(512.f)), "invalid sparse operand");
    }
    require(shifter_a8::project_row(a, w.data(), 0.5f).output == 5*shifter_a8::bf16(std::sqrt(512.f)),
            "incorrect sparse correction or output scale");
    for (size_t i = 0; i < k; ++i) {
        x[i] = i%512 < 128 ? 1.f : 0.f;
    }
    a = prepare();
    require(a.columns.empty() && shifter_a8::project_row(a, w.data(), 1).accum == 40*127, "outlier cap/scale failed");
}

struct error_stats {
    double square = 0;
    double ref_square = 0;
    double peak = 0;

    void add(float got, float ref) {
        require(std::isfinite(got) && std::isfinite(ref), "nonfinite A8 comparison");
        const double delta = double(got) - ref;
        square += delta*delta;
        ref_square += double(ref)*ref;
        peak = std::max(peak, std::abs(delta));
    }

    void report(const char * label, size_t n) const {
        printf("%s outputs=%zu max_abs=%.9g rmse=%.9g relative_l2=%.9g\n", label, n, peak, std::sqrt(square/n),
               ref_square ? std::sqrt(square/ref_square) : (square ? INFINITY : 0.0));
    }
};

static void check_protected_a8(const projection & p, const a8_trace & ref) {
    std::vector<shifter_a8::token> activations;
    std::vector<std::vector<float>> before_quantization(p.tokens);
    size_t code_diff = 0, scale_diff = 0, count_diff = 0, column_diff = 0, value_diff = 0, outliers = 0;
    for (size_t t = 0; t < p.tokens; ++t) {
        auto & a = activations.emplace_back(shifter_a8::prepare(p.x.data()+t*p.k, p.signs.data(), p.scale_in.data(),
                                                               p.k, &before_quantization[t]));
        for (size_t i = 0; i < p.k; ++i) {
            code_diff += a.codes[i] != ref.codes[t*p.k+i];
        }
        scale_diff += a.scale != ref.scales[t];
        require(ref.counts[t] >= 0 && ref.counts[t] <= 32, "invalid reference outlier count");
        count_diff += int(a.columns.size()) != ref.counts[t];
        outliers += ref.counts[t];
        for (size_t j = 0; j < std::min(a.columns.size(), size_t(ref.counts[t])); ++j) {
            column_diff += a.columns[j] != ref.columns[t*32+j];
            value_diff += a.values[j] != ref.values[t*32+j];
        }
    }
    printf("protected-a8 T=%zu K=%zu R=%zu codes=%zu code_diff=%zu scale_diff=%zu outliers=%zu "
           "count_diff=%zu index_diff=%zu value_diff=%zu\n", p.tokens, p.k, p.rows, p.tokens*p.k, code_diff,
           scale_diff, outliers, count_diff, column_diff, value_diff);
    std::vector<int8_t> w(p.k);
    const size_t stride = p.k/32*17;
    size_t accum_diff = 0, output_diff = 0, stored_diff = 0;
    error_stats implementation, quantization, quantization_stored, bf16_boundaries, a8_only;
    for (size_t r = 0; r < p.rows; ++r) {
        decode_sq4_row(p.packed.data()+r*stride, stride, w.data(), p.k);
        for (size_t t = 0; t < p.tokens; ++t) {
            const size_t i = t*p.rows+r;
            const auto y = shifter_a8::project_row(activations[t], w.data(), p.scale_out[r]);
            const float stored = shifter_a8::bf16(y.output);
            accum_diff += y.accum != ref.accum[i];
            output_diff += y.output != ref.output[i];
            stored_diff += stored != ref.stored[i];
            implementation.add(y.output, ref.output[i]);
            quantization.add(y.output, p.expected[i]);
            quantization_stored.add(stored, p.expected[i]);
            double dot = 0;
            for (size_t j = 0; j < p.k; ++j) {
                dot += double(before_quantization[t][j])*w[j];
            }
            const float rounded_input_output = float(dot*p.scale_out[r]);
            bf16_boundaries.add(rounded_input_output, p.expected[i]);
            a8_only.add(y.output, rounded_input_output);
        }
    }
    const size_t n = p.tokens*p.rows;
    printf("int32_diff=%zu final_f32_diff=%zu stored_bf16_diff=%zu\n", accum_diff, output_diff, stored_diff);
    implementation.report("implementation/author-A8", n);
    quantization.report("A8/preexisting-FP32", n);
    quantization_stored.report("stored-BF16/preexisting-FP32", n);
    bf16_boundaries.report("before-A8/preexisting-FP32", n);
    a8_only.report("A8/before-A8", n);
    require(!(code_diff || scale_diff || count_diff || column_diff || value_diff || accum_diff || output_diff || stored_diff),
            "protected-a8 stage mismatch");
}

#ifdef SHIFTER_SQ4_CUDA
static void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template<class T>
struct cuda_buffer {
    T * data;
    const size_t count;

    explicit cuda_buffer(size_t n) : count(n) {
        cuda_check(cudaMalloc(reinterpret_cast<void **>(&data), count*sizeof(T)));
    }
    explicit cuda_buffer(const std::vector<T> & src) : cuda_buffer(src.size()) {
        cuda_check(cudaMemcpy(data, src.data(), count*sizeof(T), cudaMemcpyHostToDevice));
    }
    ~cuda_buffer() { cudaFree(data); }
    cuda_buffer(const cuda_buffer &) = delete;

    std::vector<T> read() const {
        std::vector<T> result(count);
        cuda_check(cudaMemcpy(result.data(), data, count*sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

struct cuda_event {
    cudaEvent_t event;
    cuda_event() { cuda_check(cudaEventCreate(&event)); }
    ~cuda_event() { cudaEventDestroy(event); }
    cuda_event(const cuda_event &) = delete;
};

static std::vector<uint16_t> bf16_words(const std::vector<float> & src) {
    std::vector<uint16_t> result(src.size());
    std::transform(src.begin(), src.end(), result.begin(), [](float f) { return ggml_fp32_to_bf16(f).bits; });
    return result;
}

template<class T>
static size_t differences(const std::vector<T> & got, const std::vector<T> & ref) {
    require(got.size() == ref.size(), "A8 trace length mismatch");
    size_t n = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        n += std::memcmp(&got[i], &ref[i], sizeof(T)) != 0;
    }
    return n;
}

static int cuda0_compute_major() {
    int major;
    cuda_check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    return major;
}

struct cuda_a8_buffers {
    cuda_buffer<int8_t> codes;
    cuda_buffer<float> scales, values, output;
    cuda_buffer<int32_t> counts, columns, accum;

    cuda_a8_buffers(size_t tokens, size_t k, size_t rows, size_t groups = 1) :
        codes(tokens*k), scales(tokens*groups), values(tokens*groups*32), output(tokens*rows),
        counts(tokens*groups), columns(tokens*groups*32), accum(tokens*rows*groups) {}

    shifter_ffn_a8 operands() const { return {codes.data, scales.data, counts.data, columns.data, values.data}; }
};

static void check_cuda_trace(const char * label, const cuda_a8_buffers & a, const a8_trace & ref, size_t groups = 1) {
    const size_t tokens = a.counts.count/groups, k = a.codes.count/tokens, rows = a.output.count/tokens;
    const size_t code_diff = differences(a.codes.read(), ref.codes);
    const size_t scale_diff = differences(a.scales.read(), ref.scales);
    const auto got_counts = a.counts.read();
    const auto got_columns = a.columns.read();
    const auto got_values = a.values.read();
    const size_t count_diff = differences(got_counts, ref.counts);
    size_t outliers = 0, column_diff = 0, value_diff = 0;
    for (size_t t = 0; t < a.counts.count; ++t) {
        require(ref.counts[t] >= 0 && ref.counts[t] <= 32, "invalid reference outlier count");
        outliers += ref.counts[t];
        for (int j = 0; j < std::min(got_counts[t], ref.counts[t]); ++j) {
            const size_t i = t*32+j;
            column_diff += got_columns[i] != ref.columns[i];
            value_diff += std::memcmp(&got_values[i], &ref.values[i], sizeof(float)) != 0;
        }
    }
    const size_t accum_diff = differences(a.accum.read(), ref.accum);
    const size_t output_diff = differences(a.output.read(), ref.output);
    printf("%s T=%zu K=%zu R=%zu groups=%zu codes=%zu code_diff=%zu scale_diff=%zu outliers=%zu "
           "count_diff=%zu index_diff=%zu value_diff=%zu\n", label, tokens, k, rows, groups, tokens*k, code_diff,
           scale_diff, outliers, count_diff, column_diff, value_diff);
    printf("int32_values=%zu int32_diff=%zu outputs=%zu final_f32_diff=%zu\n", ref.accum.size(), accum_diff, tokens*rows, output_diff);
    require(!(code_diff || scale_diff || count_diff || column_diff || value_diff || accum_diff || output_diff), label);
}

template<class F>
static float cuda_median_ms(F run) {
    cuda_event start, stop;
    std::array<float, 20> samples;
    for (int i = 0; i < 5; ++i) {
        run();
    }
    for (float & ms : samples) {
        cuda_check(cudaEventRecord(start.event));
        run();
        cuda_check(cudaEventRecord(stop.event));
        cuda_check(cudaEventSynchronize(stop.event));
        cuda_check(cudaEventElapsedTime(&ms, start.event, stop.event));
    }
    std::sort(samples.begin(), samples.end());
    return (samples[9] + samples[10])*0.5f;
}

static void check_protected_a8_cuda(const projection & p, const a8_trace & ref, bool bench) {
    require(p.k == 5120 && p.rows <= 17408 && p.tokens <= INT_MAX/p.rows, "invalid protected-a8 gate dimensions");
    cuda_check(cudaSetDevice(0));
    require(cuda0_compute_major() >= 8, "CUDA0 protected-a8 requires compute capability 8.0 or newer");
    const cuda_buffer<uint16_t> x(bf16_words(p.x)), signs(bf16_words(p.signs)), si(bf16_words(p.scale_in)),
                                so(bf16_words(p.scale_out));
    const cuda_buffer<uint8_t> packed(p.packed);
    const size_t n = p.tokens*p.rows;
    const cuda_a8_buffers a(p.tokens, p.k, p.rows);
    const cuda_buffer<uint16_t> stored(n);
    auto run = [&](bool trace) {
        shifter_sq4_gate_cuda(int(p.rows), int(p.tokens), x.data, packed.data, signs.data, si.data, so.data,
                              a.codes.data, a.scales.data, a.counts.data, a.columns.data, a.values.data,
                              trace ? a.accum.data : nullptr, trace ? a.output.data : nullptr, stored.data, nullptr);
        cuda_check(cudaGetLastError());
    };
    run(true);
    check_cuda_trace("CUDA0 protected-a8", a, ref);
    const auto expected_stored = bf16_words(ref.stored);
    const size_t stored_diff = differences(stored.read(), expected_stored);
    printf("stored_bf16_diff=%zu\n", stored_diff);
    require(!stored_diff, "CUDA protected-a8 stored output mismatch");
    if (bench) {
        cuda_check(cudaMemset(stored.data, 0xff, n*sizeof(uint16_t)));
        const float ms = cuda_median_ms([&] { run(false); });
        const size_t bench_diff = differences(stored.read(), expected_stored);
        printf("CUDA0 packed-SQ4 protected-a8 warmup=5 iterations=20 median_ms=%.6f stored_bf16_diff=%zu\n",
               ms, bench_diff);
        require(!bench_diff, "CUDA protected-a8 benchmark output mismatch");
    }
}

static std::vector<uint16_t> fixture_bf16(ggml_context * ctx, const std::string & name,
                                         size_t width, size_t height, bool round_input = false) {
    const auto values = read_array<float>(ctx, name, GGML_TYPE_F32, width, height);
    for (float value : values) {
        require(std::isfinite(value) && (round_input || value == shifter_a8::bf16(value)), name.c_str());
    }
    return bf16_words(values);
}

struct cuda_ffn_projection {
    cuda_buffer<uint8_t> packed;
    cuda_buffer<uint16_t> signs, scale_in, scale_out;

    cuda_ffn_projection(ggml_context * ctx, const std::string & prefix, size_t k, size_t rows, size_t block_bytes) :
        packed(read_array<uint8_t>(ctx, prefix+"packed", GGML_TYPE_I8, k/32*block_bytes, rows)),
        signs(fixture_bf16(ctx, prefix+"signs", k, 1)), scale_in(fixture_bf16(ctx, prefix+"scale_in", k, 1)),
        scale_out(fixture_bf16(ctx, prefix+"scale_out", rows, 1)) {}

    shifter_ffn_weight weights() const { return {packed.data, signs.data, scale_in.data, scale_out.data}; }
};

static void check_ffn_bf16(const char * label, const std::vector<uint16_t> & got, const std::vector<uint16_t> & ref) {
    const size_t diff = differences(got, ref);
    printf("%s values=%zu bf16_diff=%zu\n", label, got.size(), diff);
    require(!diff, label);
}

static void check_ffn_mode(ggml_context * ctx, int tokens, bool grouped, bool bench, const uint16_t * x,
                           const uint16_t * residual, shifter_ffn_weight gate, shifter_ffn_weight up, shifter_ffn_weight down) {
    constexpr int k = 5120, f = 17408;
    const char * mode = grouped ? "grouped512" : "token-wide";
    const int groups = grouped ? k/512 : 1, down_groups = grouped ? f/512 : 1;
    const cuda_a8_buffers ga(tokens, k, f, groups), ua(tokens, k, f, groups), da(tokens, f, k, down_groups);
    const cuda_buffer<uint16_t> hidden(size_t(tokens)*f), block(size_t(tokens)*k);
    const auto hidden_ref = fixture_bf16(ctx, grouped ? "grouped.hidden" : "ffn.hidden", f, tokens);
    const auto block_ref = fixture_bf16(ctx, grouped ? "grouped.block" : "block.output", k, tokens);

    auto run_gate_up = [&](bool paired, shifter_ffn_trace trace) {
        if (!paired) {
            trace.gate = ga.output.data;
            trace.up = ua.output.data;
        }
        if (grouped) {
            shifter_ffn_grouped_gate_up_cuda(x, gate, up, ga.operands(), ua.operands(), hidden.data, paired, trace, nullptr);
        } else {
            shifter_ffn_gate_up_cuda(tokens, x, gate, up, ga.operands(), ua.operands(), hidden.data, paired, trace, nullptr);
        }
        cuda_check(cudaGetLastError());
    };
    auto run_down = [&](shifter_ffn_trace trace) {
        if (grouped) {
            shifter_ffn_grouped_down_cuda(hidden.data, down, da.operands(), residual, block.data, trace, nullptr);
        } else {
            shifter_ffn_down_cuda(tokens, hidden.data, down, da.operands(), residual, block.data, trace, nullptr);
        }
        cuda_check(cudaGetLastError());
    };
    const shifter_ffn_trace trace{ga.accum.data, ua.accum.data, ga.output.data, ua.output.data, da.accum.data, da.output.data};
    printf("CUDA0 FFN activation=%s\n", mode);
    run_gate_up(true, trace);
    run_down(trace);
    const std::string prefix = grouped ? ".grouped." : ".a8.";
    check_cuda_trace("CUDA0 FFN gate", ga, read_a8_trace(ctx, "gate"+prefix, k, f, tokens, groups), groups);
    check_cuda_trace("CUDA0 FFN up", ua, read_a8_trace(ctx, "up"+prefix, k, f, tokens, groups), groups);
    check_ffn_bf16("paired FFN hidden", hidden.read(), hidden_ref);
    check_cuda_trace("CUDA0 FFN down", da, read_a8_trace(ctx, "down"+prefix, f, k, tokens, down_groups), down_groups);
    if (!grouped) {
        check_ffn_bf16("down F32 trace rounded to BF16", bf16_words(da.output.read()), fixture_bf16(ctx, "down.a8.stored", k, tokens));
    }
    check_ffn_bf16("FFN block output", block.read(), block_ref);
    cuda_check(cudaMemset(hidden.data, 0xff, hidden.count*sizeof(uint16_t)));
    cuda_check(cudaMemset(ga.output.data, 0xff, ga.output.count*sizeof(float)));
    cuda_check(cudaMemset(ua.output.data, 0xff, ua.output.count*sizeof(float)));
    run_gate_up(false, {});
    check_ffn_bf16("separate FFN hidden", hidden.read(), hidden_ref);
    if (bench) {
        auto measure = [&](const char * label, bool paired, bool full, const char * order) {
            cuda_check(cudaMemset(hidden.data, 0xff, hidden.count*sizeof(uint16_t)));
            cuda_check(cudaMemset(block.data, 0xff, block.count*sizeof(uint16_t)));
            const float ms = cuda_median_ms([&] {
                run_gate_up(paired, {});
                if (full) {
                    run_down({});
                }
            });
            check_ffn_bf16("timed FFN hidden", hidden.read(), hidden_ref);
            if (full) {
                check_ffn_bf16("timed FFN block output", block.read(), block_ref);
            }
            printf("CUDA0 %s T=%d activation=%s order=%s warmup=5 iterations=20 median_ms=%.6f\n", label, tokens, mode, order, ms);
        };
        measure("separate-gate-up-swiglu", false, false, "forward");
        measure("paired-gate-up-swiglu", true, false, "forward");
        measure("paired-full-ffn", true, true, "forward");
        measure("paired-full-ffn", true, true, "reverse");
        measure("paired-gate-up-swiglu", true, false, "reverse");
        measure("separate-gate-up-swiglu", false, false, "reverse");
    }
}

static void check_ffn_cuda(const char * path, bool bench) {
    cuda_check(cudaSetDevice(0));
    require(cuda0_compute_major() >= 8, "CUDA0 FFN requires compute capability 8.0 or newer");
    ggml_context * raw = nullptr;
    gguf_context_ptr file(gguf_init_from_file(path, {false, &raw}));
    ggml_context_ptr ctx(raw);
    require(file && ctx, "could not read FFN GGUF fixture");
    constexpr int k = 5120, f = 17408;
    const auto * input = ggml_get_tensor(raw, "x");
    require(input && input->ne[1] > 0 && input->ne[1] <= INT_MAX/f, "invalid FFN token count");
    const int tokens = int(input->ne[1]);
    const cuda_buffer<uint16_t> x(fixture_bf16(raw, "x", k, tokens, true)), residual(fixture_bf16(raw, "residual", k, tokens, true));
    const cuda_ffn_projection gate(raw, "gate.", k, f, 17), up(raw, "up.", k, f, 17), down(raw, "down.", f, k, 21);
    check_ffn_mode(raw, tokens, false, bench, x.data, residual.data, gate.weights(), up.weights(), down.weights());
    if (tokens == 1) {
        check_ffn_mode(raw, tokens, true, bench, x.data, residual.data, gate.weights(), up.weights(), down.weights());
    }
}

static bool cuda0_available() {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status != cudaErrorNoDevice && status != cudaErrorInsufficientDriver) {
        cuda_check(status);
    }
    if (!devices || cuda0_compute_major() < 8) {
        puts("CUDA0 protected-a8 requires compute capability 8.0 or newer");
        return false;
    }
    return true;
}

static void test_ffn_gate_up_cuda() {
    constexpr int k = 5120, rows = 17408, tokens = 17, pitch = k/32*17;
    const cuda_buffer<uint8_t> gate(size_t(rows)*pitch), up(size_t(rows)*pitch);
    cuda_check(cudaMemset(gate.data, 0, gate.count));
    cuda_check(cudaMemset(up.data, 0, up.count));
    // Each gate row sums to 72 in its first block and each up row sums to 136 in its last block.
    cuda_check(cudaMemset2D(gate.data, pitch, 0x11, 16, rows));
    cuda_check(cudaMemset2D(gate.data+16, pitch, 0x01, 1, rows));
    cuda_check(cudaMemset2D(up.data+pitch-17, pitch, 0x22, 16, rows));
    cuda_check(cudaMemset2D(up.data+pitch-1, pitch, 0x04, 1, rows));
    const float pulse[] = {22.625f, -22.625f, 11.3125f, -11.3125f};
    std::vector<float> x(tokens*k), up_in(k, 2.f), gate_out(rows), up_out(rows);
    std::fill(up_in.end()-512, up_in.end(), 1.f);
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < k; j += 512) {
            x[t*k+j] = pulse[t%4];
        }
    }
    for (int r = 0; r < rows; ++r) {
        gate_out[r] = r%2 ? 0.98046875f/64 : 1.0078125f/32;
        up_out[r] = r%2 ? 1.0078125f/32 : 1.0234375f/64;
    }
    const cuda_buffer<uint16_t> input(bf16_words(x)), plus(bf16_words(std::vector<float>(k, 1.f))),
                                minus(bf16_words(std::vector<float>(k, -1.f))), si(bf16_words(up_in)),
                                gso(bf16_words(gate_out)), uso(bf16_words(up_out)), hidden((tokens+1)*rows);
    const cuda_a8_buffers g(tokens, k, rows), u(tokens, k, rows);
    // These are BF16(SiLU(gate) * up) for independent code magnitudes 127 and 64.
    const float answers[][2] = {{-4.5f, -3.578125f}, {-0.466796875f, -1.1875f},
                                {-0.94140625f, -0.75390625f}, {-0.302734375f, -0.435546875f}};
    for (int n : {1, tokens}) {
        std::vector<uint16_t> expected(hidden.count, 0xffff);
        for (int t = 0; t < n; ++t) {
            for (int r = 0; r < rows; ++r) {
                expected[t*rows+r] = ggml_fp32_to_bf16(answers[t%4][r%2]).bits;
            }
        }
        for (bool paired : {true, false}) {
            cuda_check(cudaMemset(hidden.data, 0xff, hidden.count*sizeof(uint16_t)));
            shifter_ffn_trace trace{};
            if (!paired) {
                trace.gate = g.output.data;
                trace.up = u.output.data;
            }
            shifter_ffn_gate_up_cuda(n, input.data, {gate.data, plus.data, plus.data, gso.data},
                                     {up.data, minus.data, si.data, uso.data}, g.operands(), u.operands(),
                                     hidden.data, paired, trace, nullptr);
            cuda_check(cudaGetLastError());
            check_ffn_bf16(paired ? "paired SQ4 gate/up" : "separate SQ4 gate/up", hidden.read(), expected);
        }
    }
    // The last up group now has a local peak of one and its active codes have magnitude 127.
    const cuda_a8_buffers grouped_gate(1, k, rows, k/512), grouped_up(1, k, rows, k/512);
    std::vector<uint16_t> expected(hidden.count, 0xffff);
    for (int r = 0; r < rows; ++r) {
        expected[r] = ggml_fp32_to_bf16(r%2 ? -3.546875f : -4.46875f).bits;
    }
    for (bool paired : {true, false}) {
        cuda_check(cudaMemset(hidden.data, 0xff, hidden.count*sizeof(uint16_t)));
        shifter_ffn_trace trace{};
        if (!paired) {
            trace.gate = grouped_gate.output.data;
            trace.up = grouped_up.output.data;
        }
        shifter_ffn_grouped_gate_up_cuda(input.data, {gate.data, plus.data, plus.data, gso.data},
                                         {up.data, minus.data, si.data, uso.data}, grouped_gate.operands(), grouped_up.operands(),
                                         hidden.data, paired, trace, nullptr);
        cuda_check(cudaGetLastError());
        check_ffn_bf16(paired ? "paired grouped SQ4 gate/up" : "separate grouped SQ4 gate/up", hidden.read(), expected);
    }
}

static int test_ffn_cuda() {
    if (!cuda0_available()) {
        return 77;
    }
    test_ffn_gate_up_cuda();
    constexpr int k = 17408, rows = 5120;
    const size_t row_bytes = k/32*21;
    const cuda_buffer<uint8_t> packed(rows*row_bytes);
    cuda_check(cudaMemset(packed.data, 0, packed.count));
    // Signed five-bit codes -16..15 and group states 0..3 sum to 232 after decoding.
    const uint8_t pattern[] = {0x30, 0xca, 0x49, 0xab, 0xbd, 0x38, 0xeb, 0xcd, 0xbb, 0xff,
                               0x20, 0x88, 0x41, 0x8a, 0x39, 0x28, 0xa9, 0xc5, 0x9a, 0x7b, 0xe4};
    cuda_check(cudaMemcpy(packed.data, pattern, sizeof(pattern), cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(packed.data+packed.count-sizeof(pattern), pattern, sizeof(pattern), cudaMemcpyHostToDevice));
    std::vector<float> x(k), si(k, 1.f), so(rows, 1.f), residual(rows);
    for (int j = 0; j < k; j += 512) {
        x[j] = 22.625f; // H512 rounds to one at every column.
    }
    si[k-32+3] = 128.f; // The last row's -26 operand crosses two bytes and enters the sparse correction.
    so.front() = 1.0078125f;
    residual.front() = -234.f;
    residual.back() = 3072.f;
    const cuda_buffer<uint16_t> input(bf16_words(x)), signs(bf16_words(std::vector<float>(k, 1.f))),
                                scale_in(bf16_words(si)), scale_out(bf16_words(so)), skip(bf16_words(residual)), output(rows);
    const cuda_a8_buffers a(1, k, rows);
    shifter_ffn_trace trace{};
    trace.down_accum = a.accum.data;
    trace.down = a.output.data;
    shifter_ffn_down_cuda(1, input.data, {packed.data, signs.data, scale_in.data, scale_out.data},
                         a.operands(), skip.data, output.data, trace, nullptr);
    cuda_check(cudaGetLastError());
    require(a.counts.read().front() == 1 && a.columns.read().front() == k-32+3 && a.values.read().front() == 128.f,
            "SQ5 down outlier mismatch");
    const auto accum = a.accum.read();
    require(accum.front() == 232*127 && accum.back() == 258*127, "SQ5 packed down dense dot mismatch");
    const auto raw = a.output.read();
    require(raw.front() == 233.8125f && raw.back() == -3070.f, "SQ5 packed down FP32 mismatch");
    std::vector<float> expected(rows);
    expected.front() = -0.1875f;
    expected.back() = 2.f;
    check_ffn_bf16("SQ5 packed down with residual", output.read(), bf16_words(expected));
    const uint16_t pulse = ggml_fp32_to_bf16(11.3125f).bits, last_residual = ggml_fp32_to_bf16(1536.f).bits;
    cuda_check(cudaMemcpy(input.data+k-512, &pulse, sizeof(pulse), cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(skip.data+rows-1, &last_residual, sizeof(last_residual), cudaMemcpyHostToDevice));
    const cuda_a8_buffers grouped(1, k, rows, k/512);
    trace.down_accum = grouped.accum.data;
    trace.down = grouped.output.data;
    shifter_ffn_grouped_down_cuda(input.data, {packed.data, signs.data, scale_in.data, scale_out.data},
                                 grouped.operands(), skip.data, output.data, trace, nullptr);
    cuda_check(cudaGetLastError());
    const size_t last_group_slot = (k/512-1)*32;
    require(grouped.counts.read().back() == 1 && grouped.columns.read()[last_group_slot] == k-32+3 &&
            grouped.values.read()[last_group_slot] == 64.f, "grouped SQ5 down outlier mismatch");
    require(grouped.accum.read().back() == 258*127 && grouped.output.read().back() == -1535.f,
            "grouped SQ5 down projection mismatch");
    expected.back() = 1.f;
    check_ffn_bf16("grouped SQ5 packed down with residual", output.read(), bf16_words(expected));
    return 0;
}

static int test_protected_a8_cuda() {
    if (!cuda0_available()) {
        return 77;
    }
    // Two 16-token tiles, one 16-token tile, and a decode tail. The last row tile is partial.
    projection p{5120, 3, 177, {}, {}, {}, {}, {}, {}, {}};
    const size_t stride = p.k/32*17;
    p.packed.resize(p.rows*stride);
    for (size_t i = 0; i < p.packed.size(); ++i) {
        p.packed[i] = uint8_t(i*37+11);
    }
    p.scale_out = {0.25f, -0.5f, 0.125f};
    p.scale_in.resize(p.k);
    p.signs.resize(p.k);
    for (size_t i = 0; i < p.k; ++i) {
        p.signs[i] = i%3 ? 1.f : -1.f;
        p.scale_in[i] = float(i%5+1)/8;
    }
    p.x.resize(p.tokens*p.k);
    a8_trace trace;
    trace.columns.resize(p.tokens*32);
    trace.values.resize(p.tokens*32);
    std::vector<int8_t> row(p.k);
    for (size_t t = 0; t < p.tokens; ++t) {
        float * x = p.x.data() + t*p.k;
        for (size_t i = 0; i < p.k; ++i) {
            x[i] = p.signs[i]*((i%512 == t ? -1.f : 0.f) + (t%2 ? 0.f : 0.25f));
        }
        const auto a = shifter_a8::prepare(x, p.signs.data(), p.scale_in.data(), p.k);
        trace.codes.insert(trace.codes.end(), a.codes.begin(), a.codes.end());
        trace.scales.push_back(a.scale);
        trace.counts.push_back(int32_t(a.columns.size()));
        std::copy(a.columns.begin(), a.columns.end(), trace.columns.begin()+t*32);
        std::copy(a.values.begin(), a.values.end(), trace.values.begin()+t*32);
        for (size_t r = 0; r < p.rows; ++r) {
            decode_sq4_row(p.packed.data()+r*stride, stride, row.data(), p.k);
            const auto y = shifter_a8::project_row(a, row.data(), p.scale_out[r]);
            trace.accum.push_back(y.accum);
            trace.output.push_back(y.output);
            trace.stored.push_back(shifter_a8::bf16(y.output));
        }
    }
    check_protected_a8_cuda(p, trace, false);
    return 0;
}
#endif

int main(int argc, char ** argv) {
    try {
#ifdef SHIFTER_SQ4_CUDA
        if (argc == 2 && std::strcmp(argv[1], "--self-test-cuda-a8") == 0) {
            return test_protected_a8_cuda();
        }
        if (argc == 2 && std::strcmp(argv[1], "--self-test-cuda-ffn") == 0) {
            return test_ffn_cuda();
        }
#endif
        const char * device = "CPU";
        const char * fixture = nullptr;
        bool bench = false;
        bool protected_a8 = false;
        bool ffn = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--backend" && i+1 < argc) {
                device = argv[++i];
            } else if (arg == "--fixture" && i+1 < argc) {
                fixture = argv[++i];
            } else if (arg == "--bench") {
                bench = true;
            } else if (arg == "--protected-a8") {
                protected_a8 = true;
            } else if (arg == "--ffn") {
                ffn = true;
            } else {
                throw std::invalid_argument("usage: test-shifter-sq4 [--backend DEVICE] [--fixture FILE] [--protected-a8|--ffn] [--bench]");
            }
        }
        require(!bench || fixture, "--bench requires --fixture");
        if (ffn) {
            require(!protected_a8 && fixture && std::strcmp(device, "CUDA0") == 0, "--ffn requires --backend CUDA0 --fixture FILE");
#ifdef SHIFTER_SQ4_CUDA
            check_ffn_cuda(fixture, bench);
            return 0;
#else
            throw std::runtime_error("native CUDA FFN was not built");
#endif
        }
        test_block();
        test_protection();
        if (protected_a8) {
            require(fixture != nullptr, "--protected-a8 requires an A8 fixture");
            const bool cuda = std::strcmp(device, "CUDA0") == 0;
            require(cuda || std::strcmp(device, "CPU") == 0, "--protected-a8 requires CPU or CUDA0");
            require(!bench || cuda, "--protected-a8 --bench requires CUDA0");
#ifndef SHIFTER_SQ4_CUDA
            require(!cuda, "native CUDA SQ4 was not built");
#endif
            a8_trace trace;
            auto p = load_fixture(fixture, false, &trace);
#ifdef SHIFTER_SQ4_CUDA
            if (cuda) {
                check_protected_a8_cuda(p, trace, bench);
                return 0;
            }
#endif
            check_protected_a8(p, trace);
            return 0;
        }
        ggml_backend_load_all();
        auto * dev = ggml_backend_dev_by_name(device);
        if (!dev) {
            throw std::invalid_argument(std::string("device unavailable: ") + device);
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        require(backend != nullptr, "device initialization failed");
        if (std::string(ggml_backend_name(backend.get())).find("CUDA") == 0) {
            const char * mode = std::getenv("NVIDIA_TF32_OVERRIDE");
            require(mode && std::strcmp(mode, "0") == 0, "launch with NVIDIA_TF32_OVERRIDE=0 for the FP32 reference SGEMM");
        }
        auto set_threads = [](ggml_backend_t b) {
            auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(b));
            auto set = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (set) {
                set(b, 8);
            }
        };
        set_threads(backend.get());
        auto start = probe_clock::now();
        auto p = fixture ? load_fixture(fixture, bench, nullptr) : synthetic();
        printf("device=%s description=%s fixture_read_ms=%.3f\n",
               ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), elapsed_ms(start));
        const double tol = fixture ? 3e-4 : 1e-5;
        auto y = run_graph(backend.get(), p, false, bench);
        compare(device, p, y, p.expected, tol);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            ggml_backend_ptr cpu(ggml_backend_init_by_name("CPU", nullptr));
            require(cpu != nullptr, "CPU reference unavailable");
            set_threads(cpu.get());
            auto cpu_y = run_graph(cpu.get(), p, false, false);
            compare("CPU/reference", p, cpu_y, p.expected, tol);
            compare("device/CPU", p, y, cpu_y, tol);
        }
        if (bench) {
            compare("original-basis/reference", p, run_graph(backend.get(), p, true, true), p.expected, tol);
        }
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
