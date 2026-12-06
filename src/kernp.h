// SPDX-License-Identifier: MIT
// Channel-major ("planar") convolution kernels on GCC/Clang vector extensions. Data are [channel][time] with a
// per-array plane stride; the register lanes run along time, so the channel mix is broadcast weights times
// contiguous loads (no shuffles). Weights are W[k][j][i] (input channel j, output channel i).
#pragma once
#include <cstddef>
#include <cstring>

#if defined(PNAM_AVX512) && defined(__AVX512F__)
#define PNAM_HW 16
#elif defined(__AVX2__)
#define PNAM_HW 8
#else
#define PNAM_HW 4
#endif

#ifndef PNAM_CONV_I // output channels per register tile
#if PNAM_HW == 8
#define PNAM_CONV_I 4
#define PNAM_CONV_G 2 // time groups (of PNAM_HW samples) per register tile
#elif PNAM_HW == 16
#define PNAM_CONV_I 4
#define PNAM_CONV_G 4
#else
#define PNAM_CONV_I 2
#define PNAM_CONV_G 8
#endif
#endif
#ifndef PNAM_CORR_I // corr tile: output (d) channels x input (x) channels
#if PNAM_HW == 4
#define PNAM_CORR_I 4
#define PNAM_CORR_J 4
#else
#define PNAM_CORR_I 2
#define PNAM_CORR_J 4
#endif
#endif

#define INLP __attribute__((always_inline)) inline

namespace pnam {

constexpr int PW = PNAM_HW;
typedef float PV __attribute__((vector_size(PNAM_HW * 4)));

INLP PV pload(const float* p) { PV v; std::memcpy(&v, p, sizeof v); return v; }
INLP void pstore(float* p, PV v) { std::memcpy(p, &v, sizeof v); }
INLP PV pset(float s) { return PV{} + s; }
INLP float hsum(PV v) { float s = 0; for (int i = 0; i < PW; i++) s += v[i]; return s; }

template <int C> struct KernP {
	// out[i][t] = init + sum_{k,j} W[k][j][i] * x[j][t + k*dil], t in [0, n).
	// init: the C-vector `bias` if non-null, else the plane array `init` (stride is).
	template <int K, int G>
	static INLP void convBlock(float* out, long os, const float* __restrict x, long xs, long dil,
	                           const float* __restrict W, const float* bias, const float* init, long is, long t) {
		constexpr int I = C < PNAM_CONV_I ? C : PNAM_CONV_I;
		for (int ib = 0; ib < C; ib += I) {
			PV acc[I][G];
			for (int i = 0; i < I; i++)
				for (int g = 0; g < G; g++)
					acc[i][g] = bias ? pset(bias[ib + i]) : pload(init + (ib + i) * is + t + g * PW);
			for (int k = 0; k < K; k++) {
				for (int j = 0; j < C; j++) {
					const float* xp = x + j * xs + t + k * dil;
					PV xv[G];
					for (int g = 0; g < G; g++) xv[g] = pload(xp + g * PW);
					const float* wp = W + (k * C + j) * C + ib;
					for (int i = 0; i < I; i++) {
						const PV w = pset(wp[i]);
						for (int g = 0; g < G; g++) acc[i][g] += w * xv[g];
					}
				}
			}
			for (int i = 0; i < I; i++)
				for (int g = 0; g < G; g++) pstore(out + (ib + i) * os + t + g * PW, acc[i][g]);
		}
	}

	template <int K>
	static void conv(float* out, long os, const float* __restrict x, long xs, long dil, const float* __restrict W,
	                 const float* bias, const float* init, long is, long n) {
		long t = 0;
		for (; t + PNAM_CONV_G * PW <= n; t += PNAM_CONV_G * PW)
			convBlock<K, PNAM_CONV_G>(out, os, x, xs, dil, W, bias, init, is, t);
		for (; t + PW <= n; t += PW) convBlock<K, 1>(out, os, x, xs, dil, W, bias, init, is, t);
		for (; t < n; t++)
			for (int i = 0; i < C; i++) {
				float a = bias ? bias[i] : init[i * is + t];
				for (int k = 0; k < K; k++)
					for (int j = 0; j < C; j++) a += W[(k * C + j) * C + i] * x[j * xs + t + k * dil];
				out[i * os + t] = a;
			}
	}

	// G[k][j][i] += sum_t d[i][t] * x[j][t + k*dil]
	template <int K>
	static void corr(float* __restrict Gr, const float* __restrict d, long ds, const float* __restrict x, long xs,
	                 long dil, long n) {
		constexpr int I = C < PNAM_CORR_I ? C : PNAM_CORR_I, J = C < PNAM_CORR_J ? C : PNAM_CORR_J;
		const long nv = n / PW * PW;
		for (int k = 0; k < K; k++) {
			const float* xk = x + k * dil;
			for (int ib = 0; ib < C; ib += I)
				for (int jb = 0; jb < C; jb += J) {
					PV acc[I][J];
					for (int i = 0; i < I; i++)
						for (int j = 0; j < J; j++) acc[i][j] = PV{};
					for (long t = 0; t < nv; t += PW) {
						PV dv[I], xv[J];
						for (int i = 0; i < I; i++) dv[i] = pload(d + (ib + i) * ds + t);
						for (int j = 0; j < J; j++) xv[j] = pload(xk + (jb + j) * xs + t);
						for (int i = 0; i < I; i++)
							for (int j = 0; j < J; j++) acc[i][j] += dv[i] * xv[j];
					}
					for (int i = 0; i < I; i++)
						for (int j = 0; j < J; j++) {
							float s = hsum(acc[i][j]);
							for (long t = nv; t < n; t++) s += d[(ib + i) * ds + t] * xk[(jb + j) * xs + t];
							Gr[(k * C + jb + j) * C + ib + i] += s;
						}
				}
		}
	}
};

} // namespace pnam
