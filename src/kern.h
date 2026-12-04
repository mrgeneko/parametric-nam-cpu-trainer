// SPDX-License-Identifier: MIT
// Fixed-size convolution kernels on GCC/Clang vector extensions. Data are [samples][C] (channel-interleaved).
// The register width HW is chosen at build time: 4 (NEON / SSE), 8 (AVX2+FMA) or 16 (AVX-512, opt-in).
#pragma once
#include <cstddef>
#include <cstring>
#include <utility>

#if defined(PNAM_AVX512) && defined(__AVX512F__)
#define PNAM_HW 16
#elif defined(__AVX2__)
#define PNAM_HW 8
#else
#define PNAM_HW 4
#endif
#define INL __attribute__((always_inline)) inline

namespace pnam {

constexpr int HW = PNAM_HW;

template <int N> struct VT;
template <> struct VT<2> { typedef float T __attribute__((vector_size(8))); };
template <> struct VT<4> { typedef float T __attribute__((vector_size(16))); };
template <> struct VT<8> { typedef float T __attribute__((vector_size(32))); };
template <> struct VT<16> { typedef float T __attribute__((vector_size(64))); };

template <int C> struct Kern {
	static constexpr int VW = HW;                  // register width
	static constexpr int R = C >= HW ? C / HW : 1; // registers per sample
	static constexpr int S = C >= HW ? 1 : HW / C; // samples per register
	using V = typename VT<VW>::T;
	static INL V load(const float* p) { V v; std::memcpy(&v, p, sizeof v); return v; }
	static INL void store(float* p, V v) { std::memcpy(p, &v, sizeof v); }
	static INL V set1(float s) { return V{} + s; }

	template <class H, size_t... I> static INL V repChannels(H h, std::index_sequence<I...>) {
		return __builtin_shufflevector(h, h, static_cast<int>(I % C)...);
	}
	template <int J, size_t... I> static INL V pickChannel(V v, std::index_sequence<I...>) {
		return __builtin_shufflevector(v, v, static_cast<int>(I / C * C + J)...);
	}
	template <class H, size_t... I> static INL V spreadSamples(H h, std::index_sequence<I...>) {
		return __builtin_shufflevector(h, h, static_cast<int>(I / C)...);
	}
	// C per-channel values as register(s), repeated when a register holds several samples
	static INL void col(V* w, const float* p) {
		if constexpr (S == 1) {
			for (int r = 0; r < R; r++) w[r] = load(p + r * VW);
		} else {
			typename VT<C>::T h;
			std::memcpy(&h, p, sizeof h);
			w[0] = repChannels(h, std::make_index_sequence<VW>{});
		}
	}
	// one scalar per sample, spread over the register
	static INL V scal(const float* p) {
		if constexpr (S == 1) {
			return set1(p[0]);
		} else {
			typename VT<S>::T h;
			std::memcpy(&h, p, sizeof h);
			return spreadSamples(h, std::make_index_sequence<VW>{});
		}
	}
	// channel j of the sample(s) at p, broadcast within each sample
	template <int J> static INL V bc(const float* p) {
		if constexpr (S == 1) return set1(p[J]);
		else return pickChannel<J>(load(p), std::make_index_sequence<VW>{});
	}
	// out[c] += per-channel sum over a register-shaped accumulator
	static INL void addSum(float* out, const V* acc) {
		if constexpr (S == 1) {
			for (int r = 0; r < R; r++)
				for (int i = 0; i < VW; i++) out[r * VW + i] += acc[r][i];
		} else {
			for (int i = 0; i < C; i++) {
				float a = 0;
				for (int q = 0; q < S; q++) a += acc[0][i + q * C];
				out[i] += a;
			}
		}
	}
	template <int J, class F> static INL void forJ(F&& f) {
		if constexpr (J < C) {
			f.template operator()<J>();
			forJ<J + 1>(f);
		}
	}

	// out[t] = init + sum_k W[k] * x[t + k*dil];  W[k] is C columns of C floats (column j = input channel j).
	// init is a bias vector (C floats) if initStride == 0, else a per-sample source.
	template <int K>
	static void conv(float* __restrict out, const float* __restrict x, long dil, const float* __restrict W,
	                 const float* init, long initStride, long n) {
		constexpr int NG = 8; // sample groups per block
		constexpr long step = static_cast<long>(NG) * S;
		long t = 0;
		for (; t + step <= n; t += step) {
			V acc[NG][R];
#pragma GCC unroll 8
			for (int g = 0; g < NG; g++) {
				if (initStride) {
#pragma GCC unroll 2
					for (int r = 0; r < R; r++) acc[g][r] = load(init + (t + g * S) * C + r * VW);
				} else {
					col(acc[g], init);
				}
			}
			for (int k = 0; k < K; k++) {
				const float* xk = x + (t + k * dil) * C;
				forJ<0>([&]<int J>() __attribute__((always_inline)) {
					V w[R];
					col(w, W + (k * C + J) * C);
#pragma GCC unroll 8
					for (int g = 0; g < NG; g++) {
						const V s = bc<J>(xk + g * S * C);
#pragma GCC unroll 2
						for (int r = 0; r < R; r++) acc[g][r] += w[r] * s;
					}
				});
			}
#pragma GCC unroll 8
			for (int g = 0; g < NG; g++)
#pragma GCC unroll 2
				for (int r = 0; r < R; r++) store(out + (t + g * S) * C + r * VW, acc[g][r]);
		}
		for (; t < n; t++) {
			float a[C];
			for (int i = 0; i < C; i++) a[i] = init[initStride ? t * C + i : i];
			for (int k = 0; k < K; k++)
				for (int j = 0; j < C; j++)
					for (int i = 0; i < C; i++) a[i] += W[(k * C + j) * C + i] * x[(t + k * dil) * C + j];
			for (int i = 0; i < C; i++) out[t * C + i] = a[i];
		}
	}

	static constexpr int corrUnroll() {
		if constexpr (HW == 4) return R == 2 ? 1 : 4;
		else if constexpr (HW == 8) return S == 2 ? 2 : 1;
		else return C == 8 ? 2 : 4;
	}

	// G[k][j][i] += sum_t d[t][i] * x[t + k*dil][j]
	template <int K>
	static void corr(float* __restrict G, const float* __restrict d, const float* __restrict x, long dil, long n) {
		constexpr int U = corrUnroll();
		constexpr long step = static_cast<long>(U) * S;
		for (int k = 0; k < K; k++) {
			const float* xk = x + static_cast<long>(k) * dil * C;
			V acc[U][C][R];
			for (int u = 0; u < U; u++)
				for (int j = 0; j < C; j++)
					for (int r = 0; r < R; r++) acc[u][j][r] = V{};
			long t = 0;
			for (; t + step <= n; t += step) {
#pragma GCC unroll 4
				for (int u = 0; u < U; u++) {
					V dv[R];
#pragma GCC unroll 2
					for (int r = 0; r < R; r++) dv[r] = load(d + (t + u * S) * C + r * VW);
					forJ<0>([&]<int J>() __attribute__((always_inline)) {
						const V s = bc<J>(xk + (t + u * S) * C);
#pragma GCC unroll 2
						for (int r = 0; r < R; r++) acc[u][J][r] += dv[r] * s;
					});
				}
			}
			float* g = G + static_cast<long>(k) * C * C;
			for (int j = 0; j < C; j++) {
				V sum[R];
				for (int r = 0; r < R; r++) {
					sum[r] = acc[0][j][r];
					for (int u = 1; u < U; u++) sum[r] += acc[u][j][r];
				}
				addSum(g + j * C, sum);
			}
			for (; t < n; t++)
				for (int j = 0; j < C; j++)
					for (int i = 0; i < C; i++) g[j * C + i] += d[t * C + i] * xk[t * C + j];
		}
	}
};

} // namespace pnam
