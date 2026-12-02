// tests/hip/phase7a_parity.cpp - Standalone GPU parity & micro-benchmark gate for Phase 7A gfx906 decode core:
//   Pillar 1A: Dense Q6_K in-place planar packing (MMVQ R=2/R=4, fused Q6_K pair, dequant_f16/f16_ld/bf16/f32)
//   Pillar 1B: Wave64 T=32 Q4_K & IQ4_XS K-tiled MMVQ (STRATA_WAVE_MMVQ_V2=4/5 vs baseline =2)
//   Pillar 2:  Zero-extra-VRAM in-place gfx906 bit-plane Q6_K LM head (exact argmax, ties, NaN guard, full/indexed/gather)
//   Pillar 3:  Folded 2-kernel wave64 FP16 hyper-connections + atomic-free Q8_1 epilogue (STRATA_GR_SPLIT=6 vs =2/=3)
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/vhead_bitplane.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels;

#define CK(call)                                                                                              \
    do {                                                                                                      \
        cudaError_t _e = (call);                                                                              \
        if (_e != cudaSuccess) {                                                                              \
            std::fprintf(stderr, "CUDA/HIP error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                                     \
        }                                                                                                     \
    } while (0)

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = (int) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    mant = (mant + 0x00000FFFu + ((mant >> 13) & 1u)) >> 13;
    if (mant == 0x400u) return (uint16_t) (sign | ((uint32_t) (exp + 1) << 10));
    return (uint16_t) (sign | ((uint32_t) exp << 10) | mant);
}

template <typename Fn>
double bench_us(cudaStream_t s, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, s));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return (double) ms * 1000.0 / (double) iters;
}

double rel_l2(const std::vector<float>& ref, const std::vector<float>& got, int* nan_count = nullptr,
              double* max_abs = nullptr) {
    double num = 0.0, den = 0.0, ma = 0.0;
    int nans = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { ++nans; continue; }
        const double d = (double) got[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
        ma = std::max(ma, std::fabs(d));
    }
    if (nan_count) *nan_count = nans;
    if (max_abs) *max_abs = ma;
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

void fill_random_q6k(std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed) {
    const size_t nb = (size_t) (n_in / 256) * (size_t) n_out;
    buf.resize(nb * 210);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> sc_d(-60, 60);
    std::uniform_real_distribution<float> d_dist(0.0005f, 0.004f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * 210;
        for (int i = 0; i < 192; ++i) p[i] = (uint8_t) byte_d(rng);
        for (int i = 0; i < 16; ++i) p[192 + i] = (uint8_t) (int8_t) sc_d(rng);
        const uint16_t d16 = f32_to_fp16(d_dist(rng));
        p[208] = (uint8_t) (d16 & 0xffu);
        p[209] = (uint8_t) (d16 >> 8);
    }
}

void fill_random_q4k(std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed) {
    const size_t nb = (size_t) (n_in / 256) * (size_t) n_out;
    buf.resize(nb * 144);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> d_dist(0.0005f, 0.005f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * 144;
        const uint16_t d = f32_to_fp16(d_dist(rng));
        const uint16_t dm = f32_to_fp16(d_dist(rng) * 0.5f);
        p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
        p[2] = (uint8_t) (dm & 0xffu); p[3] = (uint8_t) (dm >> 8);
        for (int i = 4; i < 144; ++i) p[i] = (uint8_t) byte_d(rng);
    }
}

void fill_random_iq4xs(std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed) {
    const size_t nb = (size_t) (n_in / 256) * (size_t) n_out;
    buf.resize(nb * 136);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> d_dist(0.0005f, 0.005f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * 136;
        const uint16_t d = f32_to_fp16(d_dist(rng));
        p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
        for (int i = 2; i < 136; ++i) p[i] = (uint8_t) byte_d(rng);
    }
}

void fill_random_q80(std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed) {
    const size_t nb = (size_t) (n_in / 32) * (size_t) n_out;
    buf.resize(nb * 34);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> q_d(-127, 127);
    std::uniform_real_distribution<float> d_dist(0.0005f, 0.005f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * 34;
        const uint16_t d = f32_to_fp16(d_dist(rng));
        p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
        for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) q_d(rng);
    }
}

void make_x_q8_1(const std::vector<float>& hx, int n_in, int ncols, void* dx_q8_1, cudaStream_t s) {
    float* dx_f = nullptr;
    CK(cudaMalloc(&dx_f, hx.size() * sizeof(float)));
    CK(cudaMemcpyAsync(dx_f, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    native_quantize_q8_1(dx_f, dx_q8_1, n_in, ncols, s);
    CK(cudaStreamSynchronize(s));
    CK(cudaFree(dx_f));
}

bool test_pillar1_q6k_dense(cudaStream_t s) {
    std::printf("\n=== Pillar 1A: Dense Q6_K In-Place Planar Packing ===\n");
    const int n_in = 2560;
    const int n_out = 10240;
    const int n_out_kv = 512;
    std::vector<uint8_t> h_raw, h_pack, h_raw2, h_pack2;
    fill_random_q6k(h_raw, n_in, n_out, 101);
    h_pack.resize(h_raw.size());
    native_q6_k_pack_host(h_raw.data(), h_pack.data(), n_in, n_out);

    fill_random_q6k(h_raw2, n_in, n_out_kv, 102);
    h_pack2.resize(h_raw2.size());
    native_q6_k_pack_host(h_raw2.data(), h_pack2.data(), n_in, n_out_kv);

    void *dw_raw = nullptr, *dw_pk = nullptr, *dw_raw_k = nullptr, *dw_pk_k = nullptr, *dw_pk_v = nullptr;
    void *dx = nullptr;
    float *dy_ref = nullptr, *dy_got = nullptr, *dy2_ref = nullptr, *dy2_got = nullptr;
    CK(cudaMalloc(&dw_raw, h_raw.size()));
    CK(cudaMalloc(&dw_pk, h_pack.size()));
    CK(cudaMalloc(&dw_raw_k, h_raw2.size()));
    CK(cudaMalloc(&dw_pk_k, h_pack2.size()));
    CK(cudaMalloc(&dw_pk_v, h_pack2.size()));
    CK(cudaMemcpy(dw_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw_pk, h_pack.data(), h_pack.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw_raw_k, h_raw2.data(), h_raw2.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw_pk_k, h_pack2.data(), h_pack2.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw_pk_v, h_pack2.data(), h_pack2.size(), cudaMemcpyHostToDevice));

    native_q6_k_packed_register(dw_pk, dw_pk, n_in, n_out, false);
    native_q6_k_packed_register(dw_pk_k, dw_pk_k, n_in, n_out_kv, false);
    native_q6_k_packed_register(dw_pk_v, dw_pk_v, n_in, n_out_kv, false);

    CK(cudaMalloc(&dx, native_q8_1_bytes(n_in, 8)));
    CK(cudaMalloc(&dy_ref, (size_t) 8 * n_out * sizeof(float)));
    CK(cudaMalloc(&dy_got, (size_t) 8 * n_out * sizeof(float)));
    CK(cudaMalloc(&dy2_ref, (size_t) 8 * n_out_kv * sizeof(float)));
    CK(cudaMalloc(&dy2_got, (size_t) 8 * n_out_kv * sizeof(float)));

    std::mt19937 rng(202);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t) 8 * n_in);
    for (float& v : hx) v = nd(rng);
    make_x_q8_1(hx, n_in, 8, dx, s);

    // Bitwise MMVQ parity (raw default V2=5, R=4 V2=8, packed R=1/2/3/4) vs reference wave kernel (V2=0) across T = 1, 2, 4, 6, 8
    for (int T : {1, 2, 4, 6, 8}) {
        native_mmvq_set_b6_rows(0);
        native_q6_k_mmvq(dw_raw, dx, dy_ref, n_in, n_out, T, s);
        std::vector<float> a((size_t) T * n_out), b((size_t) T * n_out);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(a.data(), dy_ref, a.size() * 4, cudaMemcpyDeviceToHost));
        for (int m : {5, 8}) {
            native_mmvq_set_b6_rows(m);
            native_q6_k_mmvq(dw_raw, dx, dy_got, n_in, n_out, T, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(b.data(), dy_got, b.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) {
                std::fprintf(stderr, "FAIL Pillar 1A Q6_K raw mode=%d T=%d differs from reference!\n", m, T);
                return false;
            }
        }
        native_mmvq_set_b6_rows(5);
        for (int r : {1, 2, 3, 4}) {
            native_q6_k_set_pack_rows(r);
            native_q6_k_mmvq(dw_pk, dx, dy_got, n_in, n_out, T, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(b.data(), dy_got, b.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) {
                std::fprintf(stderr, "FAIL Pillar 1A Q6_K packed MMVQ T=%d mode=%d differs!\n", T, r);
                return false;
            }
        }
        // Fused pair [K; V] bitwise parity (raw + packed)
        native_mmvq_set_b6_rows(0);
        native_q6_k_mmvq(dw_raw_k, dx, dy2_ref, n_in, n_out_kv, T, s);
        native_mmvq_set_b6_rows(5);
        const bool paired_raw = native_mmvq_pair(14, dw_raw_k, dw_raw_k, dx, dy_got, dy2_got, n_in, n_out_kv, T, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> kref((size_t) T * n_out_kv), kg1((size_t) T * n_out_kv), kg2((size_t) T * n_out_kv);
        CK(cudaMemcpy(kref.data(), dy2_ref, kref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(kg1.data(), dy_got, kg1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(kg2.data(), dy2_got, kg2.size() * 4, cudaMemcpyDeviceToHost));
        if (!paired_raw || std::memcmp(kref.data(), kg1.data(), kref.size() * 4) != 0 ||
            std::memcmp(kref.data(), kg2.data(), kref.size() * 4) != 0) {
            std::fprintf(stderr, "FAIL Pillar 1A Q6_K raw pair T=%d differs!\n", T);
            return false;
        }
        const bool paired = native_mmvq_pair(14, dw_pk_k, dw_pk_v, dx, dy_got, dy2_got, n_in, n_out_kv, T, s);
        if (!paired) {
            std::fprintf(stderr, "FAIL Pillar 1A Q6_K packed pair returned false at T=%d\n", T);
            return false;
        }
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(kg1.data(), dy_got, kg1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(kg2.data(), dy2_got, kg2.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(kref.data(), kg1.data(), kref.size() * 4) != 0 ||
            std::memcmp(kref.data(), kg2.data(), kref.size() * 4) != 0) {
            std::fprintf(stderr, "FAIL Pillar 1A Q6_K packed pair T=%d differs!\n", T);
            return false;
        }
    }
    native_q6_k_set_pack_rows(2);

    // Bitwise dequant parity (f16, f16_ld with offset+stride, bf16, f32)
    {
        const int64_t row0 = 17, rows = 64, ld = 2624;
        uint16_t *dq_ref = nullptr, *dq_got = nullptr;
        float *dqf_ref = nullptr, *dqf_got = nullptr;
        CK(cudaMalloc(&dq_ref, (size_t) rows * ld * 2));
        CK(cudaMalloc(&dq_got, (size_t) rows * ld * 2));
        CK(cudaMalloc(&dqf_ref, (size_t) rows * n_in * 4));
        CK(cudaMalloc(&dqf_got, (size_t) rows * n_in * 4));
        CK(cudaMemset(dq_ref, 0x55, (size_t) rows * ld * 2));
        CK(cudaMemset(dq_got, 0x55, (size_t) rows * ld * 2));

        dequant_f16_ld(14, dw_raw, row0, rows, n_in, ld, dq_ref, s);
        dequant_f16_ld(14, dw_pk, row0, rows, n_in, ld, dq_got, s);
        CK(cudaStreamSynchronize(s));
        std::vector<uint16_t> h1((size_t) rows * ld), h2((size_t) rows * ld);
        CK(cudaMemcpy(h1.data(), dq_ref, h1.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h2.data(), dq_got, h2.size() * 2, cudaMemcpyDeviceToHost));
        if (std::memcmp(h1.data(), h2.data(), h1.size() * 2) != 0) {
            std::fprintf(stderr, "FAIL Pillar 1A dequant_f16_ld Q6_K packed differs!\n");
            return false;
        }

        dequant_bf16(14, dw_raw, row0, rows, n_in, dq_ref, s);
        dequant_bf16(14, dw_pk, row0, rows, n_in, dq_got, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(h1.data(), dq_ref, (size_t) rows * n_in * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h2.data(), dq_got, (size_t) rows * n_in * 2, cudaMemcpyDeviceToHost));
        if (std::memcmp(h1.data(), h2.data(), (size_t) rows * n_in * 2) != 0) {
            std::fprintf(stderr, "FAIL Pillar 1A dequant_bf16 Q6_K packed differs!\n");
            return false;
        }

        dequant_f32(14, dw_raw, row0, rows, n_in, dqf_ref, s);
        dequant_f32(14, dw_pk, row0, rows, n_in, dqf_got, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> f1((size_t) rows * n_in), f2((size_t) rows * n_in);
        CK(cudaMemcpy(f1.data(), dqf_ref, f1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(f2.data(), dqf_got, f2.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(f1.data(), f2.data(), f1.size() * 4) != 0) {
            std::fprintf(stderr, "FAIL Pillar 1A dequant_f32 Q6_K packed differs!\n");
            return false;
        }
        CK(cudaFree(dq_ref)); CK(cudaFree(dq_got)); CK(cudaFree(dqf_ref)); CK(cudaFree(dqf_got));
    }
    std::printf("  PASS: Q6_K dense packed MMVQ (R=2/R=4), pair, dequant_f16_ld/bf16/f32: 0 bitwise diffs!\n");

    for (int T : {1, 4, 6, 8}) {
        native_mmvq_set_b6_rows(0);
        const double t_raw0 = bench_us(s, 5, 40, [&] { native_q6_k_mmvq(dw_raw, dx, dy_ref, n_in, n_out, T, s); });
        native_mmvq_set_b6_rows(5);
        const double t_raw5 = bench_us(s, 5, 40, [&] { native_q6_k_mmvq(dw_raw, dx, dy_ref, n_in, n_out, T, s); });
        native_mmvq_set_b6_rows(8);
        const double t_raw8 = bench_us(s, 5, 40, [&] { native_q6_k_mmvq(dw_raw, dx, dy_ref, n_in, n_out, T, s); });
        native_q6_k_set_pack_rows(2);
        const double t_pk2 = bench_us(s, 5, 40, [&] { native_q6_k_mmvq(dw_pk, dx, dy_got, n_in, n_out, T, s); });
        native_q6_k_set_pack_rows(4);
        const double t_pk4 = bench_us(s, 5, 40, [&] { native_q6_k_mmvq(dw_pk, dx, dy_got, n_in, n_out, T, s); });
        std::printf("  BENCH Q6_K 2560x10240 T=%d: raw0=%.1f | kt_R2(def)=%.1f (%.2fx) | kt_R4=%.1f (%.2fx) | pk_R2=%.1f | pk_R4=%.1f us\n",
                    T, t_raw0, t_raw5, t_raw0 / t_raw5, t_raw8, t_raw0 / t_raw8, t_pk2, t_pk4);
    }
    native_mmvq_set_b6_rows(-1);
    for (int T : {4, 6, 8}) {
        native_mmvq_set_b6_rows(2);
        const double t_rp = bench_us(s, 5, 40, [&] { native_mmvq_pair(14, dw_raw_k, dw_raw_k, dx, dy_got, dy2_got, n_in, n_out_kv, T, s); });
        native_mmvq_set_b6_rows(5);
        const double t_r5 = bench_us(s, 5, 40, [&] { native_mmvq_pair(14, dw_raw_k, dw_raw_k, dx, dy_got, dy2_got, n_in, n_out_kv, T, s); });
        const double t_pp = bench_us(s, 5, 40, [&] { native_mmvq_pair(14, dw_pk_k, dw_pk_v, dx, dy_got, dy2_got, n_in, n_out_kv, T, s); });
        std::printf("  BENCH Q6_K pair 2560x512 T=%d: raw2=%.1f | raw5(nol)=%.1f (%.2fx) | pk=%.1f (%.2fx) us\n",
                    T, t_rp, t_r5, t_rp / t_r5, t_pp, t_rp / t_pp);
    }
    native_mmvq_set_b6_rows(0);

    native_q6_k_set_pack_rows(2);
    native_q6_k_packed_unregister(dw_pk);
    native_q6_k_packed_unregister(dw_pk_k);
    native_q6_k_packed_unregister(dw_pk_v);
    CK(cudaFree(dw_raw)); CK(cudaFree(dw_pk)); CK(cudaFree(dw_raw_k)); CK(cudaFree(dw_pk_k)); CK(cudaFree(dw_pk_v));
    CK(cudaFree(dx)); CK(cudaFree(dy_ref)); CK(cudaFree(dy_got)); CK(cudaFree(dy2_ref)); CK(cudaFree(dy2_got));
    return true;
}

bool test_pillar1_q4k_iq4xs(cudaStream_t s) {
    std::printf("\n=== Pillar 1B: Zero-Div/0-Conflict SHARE_X Wave64 Q4_K, IQ4_XS & Q8_0 ===\n");
    const int n_in = 2560;
    const int n_q4 = 6144, n_iq = 12288, n_q8 = 6144;
    std::vector<uint8_t> h_q4, h_iq, h_q8, h_q8_pk;
    fill_random_q4k(h_q4, n_in, n_q4, 301);
    fill_random_iq4xs(h_iq, n_in, n_iq, 302);
    fill_random_q80(h_q8, n_in, n_q8, 304);
    h_q8_pk.resize(h_q8.size());
    native_q8_0_pack_host(h_q8.data(), h_q8_pk.data(), n_in, n_q8);

    void *dw_q4 = nullptr, *dw_iq = nullptr, *dw_q8 = nullptr, *dw_q8_pk = nullptr, *dx = nullptr;
    float *dy_ref = nullptr, *dy_got = nullptr;
    CK(cudaMalloc(&dw_q4, h_q4.size()));
    CK(cudaMalloc(&dw_iq, h_iq.size()));
    CK(cudaMalloc(&dw_q8, h_q8.size()));
    CK(cudaMalloc(&dw_q8_pk, h_q8_pk.size()));
    CK(cudaMemcpy(dw_q4, h_q4.data(), h_q4.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw_iq, h_iq.data(), h_iq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw_q8, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw_q8_pk, h_q8_pk.data(), h_q8_pk.size(), cudaMemcpyHostToDevice));
    native_q8_0_packed_register(dw_q8_pk, dw_q8_pk, n_in, n_q8);
    CK(cudaMalloc(&dx, native_q8_1_bytes(n_in, 8)));
    CK(cudaMalloc(&dy_ref, (size_t) 8 * n_iq * 4));
    CK(cudaMalloc(&dy_got, (size_t) 8 * n_iq * 4));

    std::mt19937 rng(303);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t) 8 * n_in);
    for (float& v : hx) v = nd(rng);
    make_x_q8_1(hx, n_in, 8, dx, s);

    for (int T : {1, 2, 4, 6, 8}) {
        // Q4_K bitwise parity vs reference wave kernel (V2=0)
        native_mmvq_set_b6_rows(0);
        native_q4_k_mmvq(dw_q4, dx, dy_ref, n_in, n_q4, T, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> ref((size_t) T * n_q4), got((size_t) T * n_q4);
        CK(cudaMemcpy(ref.data(), dy_ref, ref.size() * 4, cudaMemcpyDeviceToHost));
        for (int m : {5, 8}) {
            native_mmvq_set_b6_rows(m);
            native_q4_k_mmvq(dw_q4, dx, dy_got, n_in, n_q4, T, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(got.data(), dy_got, got.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(ref.data(), got.data(), ref.size() * 4) != 0) {
                std::fprintf(stderr, "FAIL Pillar 1B Q4_K mode=%d T=%d differs bitwise from V2=0!\n", m, T);
                return false;
            }
        }
        // IQ4_XS bitwise parity vs reference wave kernel (V2=0)
        native_mmvq_set_b6_rows(0);
        native_iq4_xs_mmvq(dw_iq, dx, dy_ref, n_in, n_iq, T, s);
        CK(cudaStreamSynchronize(s));
        ref.resize((size_t) T * n_iq); got.resize((size_t) T * n_iq);
        CK(cudaMemcpy(ref.data(), dy_ref, ref.size() * 4, cudaMemcpyDeviceToHost));
        for (int m : {5, 8}) {
            native_mmvq_set_b6_rows(m);
            native_iq4_xs_mmvq(dw_iq, dx, dy_got, n_in, n_iq, T, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(got.data(), dy_got, got.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(ref.data(), got.data(), ref.size() * 4) != 0) {
                std::fprintf(stderr, "FAIL Pillar 1B IQ4_XS mode=%d T=%d differs bitwise from V2=0!\n", m, T);
                return false;
            }
        }
        // Q8_0 raw + packed bitwise parity vs reference wave kernel (V2=0)
        native_mmvq_set_b6_rows(0);
        native_q8_0_mmvq(dw_q8, dx, dy_ref, n_in, n_q8, T, s);
        CK(cudaStreamSynchronize(s));
        ref.resize((size_t) T * n_q8); got.resize((size_t) T * n_q8);
        CK(cudaMemcpy(ref.data(), dy_ref, ref.size() * 4, cudaMemcpyDeviceToHost));
        for (int m : {5, 8}) {
            native_mmvq_set_b6_rows(m);
            native_q8_0_mmvq(dw_q8, dx, dy_got, n_in, n_q8, T, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(got.data(), dy_got, got.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(ref.data(), got.data(), ref.size() * 4) != 0) {
                std::fprintf(stderr, "FAIL Pillar 1B Q8_0 raw mode=%d T=%d differs bitwise from V2=0!\n", m, T);
                return false;
            }
        }
        native_q8_0_mmvq(dw_q8_pk, dx, dy_got, n_in, n_q8, T, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(got.data(), dy_got, got.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(ref.data(), got.data(), ref.size() * 4) != 0) {
            std::fprintf(stderr, "FAIL Pillar 1B Q8_0 packed T=%d differs bitwise from V2=0!\n", T);
            return false;
        }
    }
    std::printf("  PASS: Q4_K, IQ4_XS, Q8_0 (raw & packed) ktiled R=2/R=4 vs reference V2=0: 0 BITWISE DIFFS across T=1..8!\n");

    for (int T : {1, 4, 6, 8}) {
        auto run_q4 = [&](int m) {
            native_mmvq_set_b6_rows(m);
            return bench_us(s, 5, 40, [&] { native_q4_k_mmvq(dw_q4, dx, dy_got, n_in, n_q4, T, s); });
        };
        const double q0 = run_q4(0), q6 = run_q4(6), q5 = run_q4(5), q8 = run_q4(8), q9 = run_q4(9);
        std::printf("  BENCH Q4_K   2560x6144  T=%d: ref0=%.1f | r1_nol=%.1f | kt_R2(def)=%.1f (%.2fx vs nol) | kt_R4=%.1f | kt_R1=%.1f us\n",
                    T, q0, q6, q5, q6 / q5, q8, q9);
    }
    for (int T : {1, 4, 6, 8}) {
        auto run_iq = [&](int m) {
            native_mmvq_set_b6_rows(m);
            return bench_us(s, 5, 40, [&] { native_iq4_xs_mmvq(dw_iq, dx, dy_got, n_in, n_iq, T, s); });
        };
        const double i0 = run_iq(0), i6 = run_iq(6), i5 = run_iq(5), i8 = run_iq(8), i9 = run_iq(9);
        std::printf("  BENCH IQ4_XS 2560x12288 T=%d: ref0=%.1f | r1_nol=%.1f | kt_R2(def)=%.1f (%.2fx vs nol) | kt_R4=%.1f | kt_R1=%.1f us\n",
                    T, i0, i6, i5, i6 / i5, i8, i9);
    }
    for (int T : {1, 4, 6, 8}) {
        auto run_q8 = [&](int m) {
            native_mmvq_set_b6_rows(m);
            return bench_us(s, 5, 40, [&] { native_q8_0_mmvq(dw_q8, dx, dy_got, n_in, n_q8, T, s); });
        };
        const double t0 = run_q8(0), t5 = run_q8(5), t8 = run_q8(8);
        const double tpk = bench_us(s, 5, 40, [&] { native_q8_0_mmvq(dw_q8_pk, dx, dy_got, n_in, n_q8, T, s); });
        std::printf("  BENCH Q8_0   2560x6144  T=%d: ref0=%.1f | kt_R2(def)=%.1f (%.2fx) | kt_R4=%.1f | Q8P=%.1f (%.2fx) us\n",
                    T, t0, t5, t0 / t5, t8, tpk, t0 / tpk);
    }

    native_mmvq_set_b6_rows(-1);
    native_q8_0_packed_unregister(dw_q8_pk);
    CK(cudaFree(dw_q4)); CK(cudaFree(dw_iq)); CK(cudaFree(dw_q8)); CK(cudaFree(dw_q8_pk));
    CK(cudaFree(dx)); CK(cudaFree(dy_ref)); CK(cudaFree(dy_got));
    return true;
}

bool test_pillar2_bitplane_head(cudaStream_t s) {
    std::printf("\n=== Pillar 2: Zero-Extra-VRAM In-Place gfx906 Bit-Plane LM Head (2560x248320) ===\n");
    const int n_in = 2560;
    const int n_out = 248320;
    std::vector<uint8_t> h_raw;
    fill_random_q6k(h_raw, n_in, n_out, 401);
    // Plant an exact duplicate row pair (row 1000 and row 200000) to verify lowest-index tie-breaking!
    const size_t row_bytes = (size_t) (n_in / 256) * 210;
    std::memcpy(h_raw.data() + (size_t) 200000 * row_bytes, h_raw.data() + (size_t) 1000 * row_bytes, row_bytes);

    void *dw_raw = nullptr, *dw_bp = nullptr, *dx = nullptr, *d_arg_scratch = nullptr;
    float *d_logits_ref = nullptr, *d_logits_bp = nullptr;
    int32_t *d_tok_ref = nullptr, *d_tok_bp = nullptr;
    uint32_t *d_nf = nullptr;
    CK(cudaMalloc(&dw_raw, h_raw.size()));
    CK(cudaMalloc(&dw_bp, h_raw.size()));
    CK(cudaMemcpy(dw_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw_bp, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dx, native_q8_1_bytes(n_in, 8)));
    CK(cudaMalloc(&d_logits_ref, (size_t) 8 * n_out * 4));
    CK(cudaMalloc(&d_logits_bp, (size_t) 8 * n_out * 4));
    CK(cudaMalloc(&d_tok_ref, 8 * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok_bp, 8 * sizeof(int32_t)));
    CK(cudaMalloc(&d_nf, 8 * kNonfiniteBlocks * sizeof(uint32_t)));
    CK(cudaMalloc(&d_arg_scratch, argmax_rows_scratch_bytes(8)));
    CK(cudaMemset(d_arg_scratch, 0, argmax_rows_scratch_bytes(8)));

    BitplaneHeadHandle* bp = vhead_bitplane_create(14, dw_bp, n_in, n_out);
    if (!bp) {
        std::fprintf(stderr, "FAIL Pillar 2: vhead_bitplane_create returned nullptr!\n");
        return false;
    }
    const double extra_mib = (double) vhead_bitplane_bytes(bp) / (1024.0 * 1024.0);
    std::printf("  In-place bitplane metadata VRAM: +%.2f MiB (zero weight copy!)\n", extra_mib);

    // 1. Verify native_q6_k_gather_rows recovers exact GGUF bytes bit-for-bit!
    {
        std::vector<int32_t> h_idx = {0, 17, 1000, 12345, 200000, n_out - 1};
        int32_t* d_idx = nullptr;
        uint8_t* d_gath = nullptr;
        CK(cudaMalloc(&d_idx, h_idx.size() * 4));
        CK(cudaMalloc(&d_gath, h_idx.size() * row_bytes));
        CK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice));
        if (!native_q6_k_gather_rows(dw_bp, d_idx, (int64_t) h_idx.size(), d_gath, s)) {
            std::fprintf(stderr, "FAIL Pillar 2: native_q6_k_gather_rows returned false!\n");
            return false;
        }
        CK(cudaStreamSynchronize(s));
        std::vector<uint8_t> h_gath(h_idx.size() * row_bytes);
        CK(cudaMemcpy(h_gath.data(), d_gath, h_gath.size(), cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < h_idx.size(); ++k) {
            if (std::memcmp(h_gath.data() + k * row_bytes, h_raw.data() + (size_t) h_idx[k] * row_bytes, row_bytes) != 0) {
                std::fprintf(stderr, "FAIL Pillar 2: native_q6_k_gather_rows byte mismatch at row %d!\n", h_idx[k]);
                return false;
            }
        }
        CK(cudaFree(d_idx)); CK(cudaFree(d_gath));
    }

    // 2. Build realistic activation vectors:
    //    - tokens 0..5: correlated with distinct planted rows (realistic sharp LLM top-1 margin ~6-15)
    //    - token 6: correlated with tied row 1000 == row 200000 (tests lowest-index tie-breaker!)
    //    - token 7: pure random normal (small margin stress test)
    std::mt19937 rng(402);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t) 8 * n_in);
    for (float& v : hx) v = nd(rng);
    // Dequantize a few rows of dw_raw to plant strong realistic correlation signals
    const int planted[7] = {42, 31337, 99999, 150000, 248319, 77777, 1000};
    float* d_deq_row = nullptr;
    CK(cudaMalloc(&d_deq_row, (size_t) n_in * 4));
    std::vector<float> h_deq_row((size_t) n_in);
    for (int t = 0; t < 7; ++t) {
        dequant_f32(14, dw_raw, planted[t], 1, n_in, d_deq_row, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(h_deq_row.data(), d_deq_row, (size_t) n_in * 4, cudaMemcpyDeviceToHost));
        for (int j = 0; j < n_in; ++j) hx[(size_t) t * n_in + j] = 0.25f * hx[(size_t) t * n_in + j] + 4.0f * h_deq_row[j];
    }
    CK(cudaFree(d_deq_row));
    make_x_q8_1(hx, n_in, 8, dx, s);

    // 3. Bitwise full logits + indexed MMVQ + exact argmax across T = 1, 2, 4, 6, 8
    native_mmvq_set_b6_rows(2);
    for (int T : {1, 2, 4, 6, 8}) {
        native_q6_k_mmvq(dw_raw, dx, d_logits_ref, n_in, n_out, T, s);
        native_q6_k_mmvq(dw_bp, dx, d_logits_bp, n_in, n_out, T, s);
        argmax_rows(d_logits_ref, T, n_out, d_arg_scratch, d_tok_ref, s);
        if (!vhead_bitplane_argmax(bp, dx, T, d_tok_bp, s, d_nf, kNonfiniteBlocks)) {
            std::fprintf(stderr, "FAIL Pillar 2: vhead_bitplane_argmax returned false at T=%d\n", T);
            return false;
        }
        CK(cudaStreamSynchronize(s));
        // Check full logits bitwise equal (for ensure_head_logits / logprobs / sampling!)
        std::vector<float> lref((size_t) T * n_out), lbp((size_t) T * n_out);
        CK(cudaMemcpy(lref.data(), d_logits_ref, lref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lbp.data(), d_logits_bp, lbp.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(lref.data(), lbp.data(), lref.size() * 4) != 0) {
            std::fprintf(stderr, "FAIL Pillar 2: full logits on bitplane buffer differ at T=%d!\n", T);
            return false;
        }
        std::vector<int32_t> tref(T), tbp(T);
        std::vector<uint32_t> hnf((size_t) T * kNonfiniteBlocks);
        CK(cudaMemcpy(tref.data(), d_tok_ref, (size_t) T * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tbp.data(), d_tok_bp, (size_t) T * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hnf.data(), d_nf, hnf.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            if (tref[t] != tbp[t]) {
                std::fprintf(stderr, "FAIL Pillar 2: argmax mismatch T=%d t=%d ref=%d (%.6f) got=%d (%.6f)\n",
                             T, t, tref[t], lref[(size_t) t * n_out + tref[t]],
                             tbp[t], lref[(size_t) t * n_out + tbp[t]]);
                return false;
            }
            if (hnf[(size_t) t * kNonfiniteBlocks] != 0u) {
                std::fprintf(stderr, "FAIL Pillar 2: spurious nonfinite flag at T=%d t=%d\n", T, t);
                return false;
            }
        }
        if (T >= 7 && tbp[6] != 1000) {
            std::fprintf(stderr, "FAIL Pillar 2: tie-breaking failed! expected 1000 got %d\n", tbp[6]);
            return false;
        }
    }

    // 4. Indexed MMVQ (STRATA_DF2_HEAD=indexed) bitwise parity on bitplane buffer
    {
        const int n_idx = 4096;
        std::vector<int32_t> h_idx(n_idx);
        std::uniform_int_distribution<int> id_d(0, n_out - 1);
        for (int i = 0; i < n_idx; ++i) h_idx[i] = id_d(rng);
        int32_t* d_idx = nullptr;
        CK(cudaMalloc(&d_idx, (size_t) n_idx * 4));
        CK(cudaMemcpy(d_idx, h_idx.data(), (size_t) n_idx * 4, cudaMemcpyHostToDevice));
        native_mmvq_indexed(14, dw_raw, d_idx, dx, d_logits_ref, n_in, n_idx, 6, s);
        native_mmvq_indexed(14, dw_bp, d_idx, dx, d_logits_bp, n_in, n_idx, 6, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> a((size_t) 6 * n_idx), b((size_t) 6 * n_idx);
        CK(cudaMemcpy(a.data(), d_logits_ref, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), d_logits_bp, b.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) {
            std::fprintf(stderr, "FAIL Pillar 2: native_mmvq_indexed on bitplane buffer differs!\n");
            return false;
        }
        CK(cudaFree(d_idx));
    }

    // 5. NaN guard check (inject an IEEE-754 NaN directly into Q81Block.ds on device)
    {
        std::vector<uint8_t> h_nan(native_q8_1_bytes(n_in, 1), 0);
        // Set block 2's fp16 scale d to quiet NaN (0x7E00)
        h_nan[2 * 36 + 0] = 0x00u;
        h_nan[2 * 36 + 1] = 0x7Eu;
        void* dx_nan = nullptr;
        CK(cudaMalloc(&dx_nan, h_nan.size()));
        CK(cudaMemcpy(dx_nan, h_nan.data(), h_nan.size(), cudaMemcpyHostToDevice));
        vhead_bitplane_argmax(bp, dx_nan, 1, d_tok_bp, s, d_nf, kNonfiniteBlocks);
        CK(cudaStreamSynchronize(s));
        uint32_t nf0 = 0;
        CK(cudaMemcpy(&nf0, d_nf, 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(dx_nan));
        if (nf0 == 0u) {
            std::fprintf(stderr, "FAIL Pillar 2: NaN Q8_1 block was not flagged in out_nonfinite!\n");
            return false;
        }
    }
    std::printf("  PASS: Bit-plane LM head exact argmax (incl. tie & NaN guard), full logits, indexed MMVQ, gather_rows: 100%% EXACT!\n");

    // 6. Benchmark vs Q6_PACKED=2 and raw(v2=2) across all 3 bitplane Stage-1 variants!
    // Replace token 7 (random Gaussian noise used above for tie/stress parity) with a realistic LLM activation
    // (cosine ~0.35 with winning row) so T=8 timing reflects real LLM decoding instead of 99%-noise fallback.
    {
        float* d_deq_row = nullptr;
        CK(cudaMalloc(&d_deq_row, (size_t) n_in * 4));
        std::vector<float> h_deq_row((size_t) n_in);
        dequant_f32(14, dw_raw, 123456, 1, n_in, d_deq_row, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(h_deq_row.data(), d_deq_row, (size_t) n_in * 4, cudaMemcpyDeviceToHost));
        for (int j = 0; j < n_in; ++j) hx[(size_t) 7 * n_in + j] = 0.25f * hx[(size_t) 7 * n_in + j] + 4.0f * h_deq_row[j];
        CK(cudaFree(d_deq_row));
        make_x_q8_1(hx, n_in, 8, dx, s);
    }
    void* dw_pk_std = nullptr;
    CK(cudaMalloc(&dw_pk_std, h_raw.size()));
    CK(cudaMemcpy(dw_pk_std, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
    native_q6_k_pack_inplace(dw_pk_std, n_in, n_out, "bench head");
    for (int T : {1, 2, 4, 6, 8}) {
        native_mmvq_set_b6_rows(5);
        const double t_raw = bench_us(s, 3, 25, [&] {
            native_q6_k_mmvq(dw_raw, dx, d_logits_ref, n_in, n_out, T, s);
            argmax_rows_nf(d_logits_ref, T, n_out, d_arg_scratch, d_tok_ref, d_nf, s);
        });
        native_q6_k_set_pack_rows(2);
        const double t_pk2 = bench_us(s, 3, 25, [&] {
            native_q6_k_mmvq(dw_pk_std, dx, d_logits_ref, n_in, n_out, T, s);
            argmax_rows_nf(d_logits_ref, T, n_out, d_arg_scratch, d_tok_ref, d_nf, s);
        });
        native_q6_k_set_pack_rows(4);
        const double t_pk4 = bench_us(s, 3, 25, [&] {
            native_q6_k_mmvq(dw_pk_std, dx, d_logits_ref, n_in, n_out, T, s);
            argmax_rows_nf(d_logits_ref, T, n_out, d_arg_scratch, d_tok_ref, d_nf, s);
        });
        std::printf("  BENCH LM Head 2560x248320 T=%d: raw_ktR2=%.1f | Q6P_ktR2=%.1f | Q6P_ktR4=%.1f us\n",
                    T, t_raw, t_pk2, t_pk4);
    }
    native_mmvq_set_b6_rows(-1);
    vhead_bitplane_set_gfx906_mode(-1);

    native_q6_k_set_pack_rows(2);
    native_q6_k_unpack(dw_pk_std);
    vhead_bitplane_destroy(bp);
    CK(cudaFree(dw_pk_std)); CK(cudaFree(dw_raw)); CK(cudaFree(dw_bp)); CK(cudaFree(dx));
    CK(cudaFree(d_logits_ref)); CK(cudaFree(d_logits_bp)); CK(cudaFree(d_tok_ref)); CK(cudaFree(d_tok_bp));
    CK(cudaFree(d_nf)); CK(cudaFree(d_arg_scratch));
    return true;
}

bool test_pillar3_folded_f16_hc(cudaStream_t s) {
    std::printf("\n=== Pillar 3: Folded 2-Kernel Wave64 FP16 Hyper-Connections (STRATA_GR_SPLIT=6) ===\n");
    constexpr int N = 2560, HC = 4, D = HC * N, LR = 320, MAXT = 8;
    std::mt19937 rng(501);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> hR((size_t) MAXT * D), hBo((size_t) MAXT * N), hInj((size_t) MAXT * HC), hWn(D);
    for (float& v : hR) v = nd(rng) * 3.0f;
    // Stress test: make token 3's residual magnitude 100,000 (> FP16 max 65,504!) to verify block scaling prevents overflow!
    for (int i = 0; i < D; ++i) hR[(size_t) 3 * D + i] *= 40000.0f;
    for (float& v : hBo) v = 0.5f * nd(rng);
    for (float& v : hInj) v = nd(rng);
    for (float& v : hWn) v = 1.0f + 0.3f * nd(rng);

    std::vector<uint16_t> hWd((size_t) LR * D), hWu((size_t) D * LR), hWi((size_t) HC * D);
    std::vector<uint16_t> hWd_f16((size_t) LR * D), hWu_f16((size_t) D * LR);
    auto bf16_to_f16 = [](uint16_t b) -> uint16_t {
        uint32_t u = (uint32_t) b << 16;
        float f; std::memcpy(&f, &u, 4);
        return f32_to_fp16(f);
    };
    for (size_t i = 0; i < hWd.size(); ++i) { hWd[i] = f32_to_bf16(0.02f * nd(rng)); hWd_f16[i] = bf16_to_f16(hWd[i]); }
    for (size_t i = 0; i < hWu.size(); ++i) { hWu[i] = f32_to_bf16(0.05f * nd(rng)); hWu_f16[i] = bf16_to_f16(hWu[i]); }
    for (uint16_t& v : hWi) v = f32_to_bf16(0.02f * nd(rng));

    float *dR = nullptr, *dBo = nullptr, *dInj = nullptr, *dWn = nullptr, *dXn = nullptr;
    float *dLo = nullptr, *dRs = nullptr, *dIo = nullptr, *dMix = nullptr;
    uint16_t *dWd = nullptr, *dWu = nullptr, *dWi = nullptr, *dWd16 = nullptr, *dWu16 = nullptr;
    uint8_t *dQ8_hc = nullptr, *dQ8_ref = nullptr;
    unsigned *dQ8_cnt = nullptr;
    const size_t q8_bytes = native_q8_1_bytes(N, MAXT);

    CK(cudaMalloc(&dR, hR.size() * 4));
    CK(cudaMalloc(&dBo, hBo.size() * 4));
    CK(cudaMalloc(&dInj, hInj.size() * 4));
    CK(cudaMalloc(&dWn, hWn.size() * 4));
    CK(cudaMalloc(&dXn, (size_t) MAXT * D * 4));
    CK(cudaMalloc(&dLo, (size_t) MAXT * LR * 4));
    CK(cudaMalloc(&dRs, (size_t) MAXT * HC * 4));
    CK(cudaMalloc(&dIo, (size_t) MAXT * HC * 4));
    CK(cudaMalloc(&dMix, (size_t) MAXT * N * 4));
    CK(cudaMalloc(&dWd, hWd.size() * 2));
    CK(cudaMalloc(&dWu, hWu.size() * 2));
    CK(cudaMalloc(&dWi, hWi.size() * 2));
    CK(cudaMalloc(&dWd16, hWd_f16.size() * 2));
    CK(cudaMalloc(&dWu16, hWu_f16.size() * 2));
    CK(cudaMalloc(&dQ8_hc, q8_bytes));
    CK(cudaMalloc(&dQ8_ref, q8_bytes));
    CK(cudaMalloc(&dQ8_cnt, (size_t) (N / 32) * sizeof(unsigned)));
    CK(cudaMemset(dQ8_cnt, 0, (size_t) (N / 32) * sizeof(unsigned)));

    CK(cudaMemcpy(dBo, hBo.data(), hBo.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dInj, hInj.data(), hInj.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWn, hWn.data(), hWn.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWd, hWd.data(), hWd.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWu, hWu.data(), hWu.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWi, hWi.data(), hWi.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWd16, hWd_f16.data(), hWd_f16.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWu16, hWu_f16.data(), hWu_f16.size() * 2, cudaMemcpyHostToDevice));

    auto run_mode = [&](int mode, int T, bool apply, bool want_q8,
                        std::vector<float>& mix, std::vector<float>& lo, std::vector<float>& io,
                        std::vector<float>& Rout, std::vector<uint8_t>& q8_out, bool* wrote_q8) {
        CK(cudaMemcpy(dR, hR.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dMix, 0, (size_t) T * N * 4));
        CK(cudaMemset(dIo, 0, (size_t) T * HC * 4));
        CK(cudaMemset(dQ8_hc, 0, native_q8_1_bytes(N, T)));
        FusedGrArgs fa[MAXT];
        for (int t = 0; t < T; ++t) {
            fa[t] = FusedGrArgs{};
            fa[t].R = dR + (size_t) t * D;
            fa[t].R_out = dR + (size_t) t * D;
            fa[t].apply = apply;
            fa[t].bo_prev = dBo + (size_t) t * N;
            fa[t].inj_prev = dInj + (size_t) t * HC;
            fa[t].w_norm = dWn;
            fa[t].w_down = (mode == 7) ? dWd16 : dWd;
            fa[t].w_up = (mode == 7) ? dWu16 : dWu;
            fa[t].w_inject = dWi;
            fa[t].eps = 1e-6f;
            fa[t].lo = dLo + (size_t) t * LR;
            fa[t].rs = dRs + (size_t) t * HC;
            fa[t].inject_out = dIo + (size_t) t * HC;
            fa[t].mixed = dMix + (size_t) t * N;
            if (want_q8) { fa[t].q8_mixed = dQ8_hc + (size_t) t * (N / 32) * 36; fa[t].q8_cnt = dQ8_cnt; }
        }
        fused_gr_set_split_override(mode);
        const bool rq8 = fused_gr_read_multi(fa, T, dXn, s);
        if (wrote_q8) *wrote_q8 = rq8;
        CK(cudaStreamSynchronize(s));
        mix.resize((size_t) T * N); lo.resize((size_t) T * LR);
        io.resize((size_t) T * HC); Rout.resize((size_t) T * D);
        CK(cudaMemcpy(mix.data(), dMix, mix.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lo.data(), dLo, lo.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(io.data(), dIo, io.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(Rout.data(), dR, Rout.size() * 4, cudaMemcpyDeviceToHost));
        if (want_q8) {
            q8_out.resize(native_q8_1_bytes(N, T));
            CK(cudaMemcpy(q8_out.data(), dQ8_hc, q8_out.size(), cudaMemcpyDeviceToHost));
        }
    };

    for (bool apply : {false, true}) {
        for (int T : {1, 2, 4, 6, 8}) {
            std::vector<float> m2, lo2, io2, r2, m3, lo3, io3, r3, m6, lo6, io6, r6;
            std::vector<uint8_t> q8_6, q8_3;
            bool wq8_3 = false, wq8_6 = false;
            run_mode(2, T, apply, false, m2, lo2, io2, r2, q8_3, nullptr);
            run_mode(3, T, apply, true, m3, lo3, io3, r3, q8_3, &wq8_3);
            run_mode(6, T, apply, true, m6, lo6, io6, r6, q8_6, &wq8_6);
            if (!wq8_3 || !wq8_6) {
                std::fprintf(stderr, "FAIL Pillar 3: GR_SPLIT=3/6 did not report q8_mixed written!\n");
                return false;
            }
            // Verify GR_SPLIT=6 (default) is 100% BITWISE IDENTICAL to GR_SPLIT=3!
            const bool eq_m = std::memcmp(m3.data(), m6.data(), m3.size() * 4) == 0;
            const bool eq_lo = std::memcmp(lo3.data(), lo6.data(), lo3.size() * 4) == 0;
            const bool eq_io = std::memcmp(io3.data(), io6.data(), io3.size() * 4) == 0;
            const bool eq_r = std::memcmp(r3.data(), r6.data(), r3.size() * 4) == 0;
            const bool eq_q8 = std::memcmp(q8_3.data(), q8_6.data(), q8_3.size()) == 0;
            if (!eq_m || !eq_lo || !eq_io || !eq_r || !eq_q8) {
                std::fprintf(stderr,
                             "FAIL Pillar 3: GR_SPLIT=6 differs bitwise from GR_SPLIT=3 at T=%d apply=%d "
                             "(eq: mix=%d lo=%d io=%d R=%d q8=%d | rel_l2: mix=%.3e lo=%.3e io=%.3e R=%.3e)!\n",
                             T, (int) apply, (int) eq_m, (int) eq_lo, (int) eq_io, (int) eq_r, (int) eq_q8,
                             rel_l2(m3, m6), rel_l2(lo3, lo6), rel_l2(io3, io6), rel_l2(r3, r6));
                return false;
            }
            int nm = 0, nl = 0, ni = 0, nr = 0;
            const double em = rel_l2(m2, m6, &nm);
            const double el = rel_l2(lo2, lo6, &nl);
            const double ei = rel_l2(io2, io6, &ni);
            const double er = rel_l2(r2, r6, &nr);
            if (nm || nl || ni || nr || em > 5e-4 || el > 5e-4 || ei > 5e-4 || er > 1e-6) {
                std::fprintf(stderr, "FAIL Pillar 3 GR_SPLIT=6 vs FP32 T=%d apply=%d: mix=%.3e lo=%.3e inj=%.3e R=%.3e nans=%d/%d/%d/%d\n",
                             T, (int) apply, em, el, ei, er, nm, nl, ni, nr);
                return false;
            }
            native_quantize_q8_1(dMix, dQ8_ref, N, T, s);
            CK(cudaStreamSynchronize(s));
            std::vector<uint8_t> q8_ref(native_q8_1_bytes(N, T));
            CK(cudaMemcpy(q8_ref.data(), dQ8_ref, q8_ref.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(q8_6.data(), q8_ref.data(), q8_ref.size()) != 0) {
                std::fprintf(stderr, "FAIL Pillar 3: GR_SPLIT=6 q8_mixed differs from native_quantize_q8_1 at T=%d apply=%d!\n",
                             T, (int) apply);
                return false;
            }
        }
    }
    std::printf("  PASS: GR_SPLIT=6 (default) vs GR_SPLIT=3: 0 BITWISE DIFFS; vs FP32 (incl. |R|~100k): rel_l2 < 5e-4, 0 NaNs, q8_mixed BITWISE EXACT!\n");

    // Micro-benchmark: GR3+q8sep vs GR3+q8fuse vs GR6(default)+q8fuse
    for (int T : {1, 4, 6, 8}) {
        FusedGrArgs fa3[MAXT], fa3f[MAXT];
        for (int t = 0; t < T; ++t) {
            fa3[t] = FusedGrArgs{};
            fa3[t].R = dR + (size_t) t * D; fa3[t].R_out = dR + (size_t) t * D; fa3[t].apply = true;
            fa3[t].bo_prev = dBo + (size_t) t * N; fa3[t].inj_prev = dInj + (size_t) t * HC;
            fa3[t].w_norm = dWn; fa3[t].w_down = dWd; fa3[t].w_up = dWu; fa3[t].w_inject = dWi;
            fa3[t].eps = 1e-6f; fa3[t].lo = dLo + (size_t) t * LR; fa3[t].rs = dRs + (size_t) t * HC;
            fa3[t].inject_out = dIo + (size_t) t * HC; fa3[t].mixed = dMix + (size_t) t * N;
            fa3f[t] = fa3[t];
            fa3f[t].q8_mixed = dQ8_hc + (size_t) t * (N / 32) * 36;
            fa3f[t].q8_cnt = dQ8_cnt;
        }
        CK(cudaMemcpy(dR, hR.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice));
        fused_gr_set_split_override(3);
        const double t3_sep = bench_us(s, 5, 60, [&] {
            fused_gr_read_multi(fa3, T, dXn, s);
            native_quantize_q8_1(dMix, dQ8_ref, N, T, s);
        });
        const double t3_fuse = bench_us(s, 5, 60, [&] {
            fused_gr_read_multi(fa3f, T, dXn, s);
        });
        CK(cudaMemcpy(dR, hR.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice));
        fused_gr_set_split_override(6);
        const double t6_fuse = bench_us(s, 5, 60, [&] {
            fused_gr_read_multi(fa3f, T, dXn, s);
        });
        std::printf("  BENCH HC read + Q8_1 T=%d: GR3+sep=%.1f | GR3+fuse=%.1f (%.2fx) | GR6(def)+fuse=%.1f (%.2fx, %+.1f us)\n",
                    T, t3_sep, t3_fuse, t3_sep / t3_fuse, t6_fuse, t3_sep / t6_fuse, t6_fuse - t3_sep);
    }

    fused_gr_set_split_override(-1);
    CK(cudaFree(dR)); CK(cudaFree(dBo)); CK(cudaFree(dInj)); CK(cudaFree(dWn)); CK(cudaFree(dXn));
    CK(cudaFree(dLo)); CK(cudaFree(dRs)); CK(cudaFree(dIo)); CK(cudaFree(dMix));
    CK(cudaFree(dWd)); CK(cudaFree(dWu)); CK(cudaFree(dWi)); CK(cudaFree(dWd16)); CK(cudaFree(dWu16));
    CK(cudaFree(dQ8_hc)); CK(cudaFree(dQ8_ref)); CK(cudaFree(dQ8_cnt));
    return true;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("phase7a_parity: no GPU available (skipping)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("phase7a_parity: GPU 0 = %s (%s)\n", prop.name, prop.gcnArchName);

    cudaStream_t s = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    bool ok = true;
    ok = test_pillar1_q6k_dense(s) && ok;
    ok = test_pillar1_q4k_iq4xs(s) && ok;
    ok = test_pillar2_bitplane_head(s) && ok;
    ok = test_pillar3_folded_f16_hc(s) && ok;

    CK(cudaStreamDestroy(s));
    if (!ok) {
        std::fprintf(stderr, "\nphase7a_parity: FAILED!\n");
        return 1;
    }
    std::printf("\nphase7a_parity: ALL PILLARS PASSED!\n");
    return 0;
}
