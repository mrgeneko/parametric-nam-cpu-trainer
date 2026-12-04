// SPDX-License-Identifier: MIT
// Forward and hand-written backward. Time is processed in chunks so that only the layer inputs and the
// pre-activations are kept for a whole segment. This file is compiled with -ffast-math.
#include "model.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "kern.h"

namespace pnam {

int historyLength() {
	int n = HEAD_KERNEL - 1;
	for (int i = 0; i < NL; i++) n += (KERNEL[i] - 1) * DILATION[i];
	return n;
}

Layout::Layout(int channels, int numParams) : C(channels), P(numParams) {
	size_t o = 0;
	auto take = [&](size_t n) { size_t r = o; o += n; return r; };
	rech = take(C);
	for (int i = 0; i < NL; i++) {
		l[i].conv = take(static_cast<size_t>(C) * C * KERNEL[i]);
		l[i].convb = take(C);
		l[i].mix = take(C);
		l[i].l1 = take(static_cast<size_t>(C) * C);
		l[i].l1b = take(C);
		l[i].film = take(static_cast<size_t>(2) * C * P);
		l[i].filmb = take(2 * C);
	}
	head = take(static_cast<size_t>(HEAD_KERNEL) * C);
	take(1); // head bias
	take(1); // head_scale
	total = o;
}

std::vector<std::pair<size_t, size_t>> Layout::tensors() const {
	std::vector<std::pair<size_t, size_t>> t;
	auto add = [&](size_t off, size_t n) { t.emplace_back(off, n); };
	add(rech, C);
	for (int i = 0; i < NL; i++) {
		add(l[i].conv, static_cast<size_t>(C) * C * KERNEL[i]);
		add(l[i].convb, C);
		add(l[i].mix, C);
		add(l[i].l1, static_cast<size_t>(C) * C);
		add(l[i].l1b, C);
		add(l[i].film, static_cast<size_t>(2) * C * P);
		add(l[i].filmb, 2 * C);
	}
	add(head, static_cast<size_t>(HEAD_KERNEL) * C);
	add(head + static_cast<size_t>(HEAD_KERNEL) * C, 1);
	add(total - 1, 1);
	return t;
}

std::vector<char> Layout::filmMask() const {
	std::vector<char> m(total, 0);
	for (int i = 0; i < NL; i++)
		for (size_t k = l[i].film; k < l[i].filmb + 2 * C; k++) m[k] = 1;
	return m;
}

std::vector<char> Layout::trainableMask() const {
	std::vector<char> m(total, 1);
	for (size_t k = l[NL - 1].l1; k < l[NL - 1].film; k++) m[k] = 0;
	return m;
}

namespace {

constexpr long CHUNK = 1024;
constexpr float SLOPE = 0.01f;

template <int C> class TierImpl final : public Tier {
	using KN = Kern<C>;
	using V = typename KN::V;
	static constexpr int VW = KN::VW, R = KN::R, S = KN::S;
	static constexpr int HK = HEAD_KERNEL;
	static constexpr int pad(int i) { return (KERNEL[i] - 1) * DILATION[i]; }

	struct Layer {
		// weights in kernel layout: wf[k][j][i], wt[k][i][j] (tap order reversed); gradients in wf layout
		std::vector<float> wf, wt, gwf, l1f, l1t, gl1, x, hpre, dh;
		float mix[C], gmix[C], bias[C], gbias[C], l1b[C], gl1b[C], gamma[C], beta[C], dg[C], db[C];
	};

public:
	TierImpl(const Layout& layout, size_t len) : lo(layout), T(static_cast<long>(len)) {
		for (int i = 0; i < NL; i++) {
			Layer& L = L_[i];
			const int K = KERNEL[i];
			L.wf.assign(K * C * C, 0);
			L.wt = L.wf;
			L.gwf = L.wf;
			L.l1f.assign(C * C, 0);
			L.l1t = L.l1f;
			L.gl1 = L.l1f;
			L.x.assign((pad(i) + T) * C, 0);
			L.hpre.assign(T * C, 0);
			L.dh.assign((std::min(CHUNK, T) + pad(i)) * C, 0);
		}
		hw.assign(HK * C, 0);
		ghw = hw;
		in.assign(T, 0);
		yRaw = in;
		yOut = in;
		dy = in;
		skip.assign((HK - 1 + T) * C, 0);
		dskip = skip;
		dx.assign(std::min(CHUNK, T) * C, 0);
		da = dx;
		tmp = dx;
		abuf = dx;
	}

	size_t length() const override { return static_cast<size_t>(T); }

	void forward(const float* w, const float* audio, const float* knobs, float* y) override {
		load(w);
		runForward(audio, knobs);
		std::copy(yOut.begin(), yOut.end(), y);
	}

	double step(const float* w, const float* audio, const float* knobs, const LossFn& lossFn, float* grad,
	            float* y) override {
		load(w);
		zeroGrad();
		runForward(audio, knobs);
		if (y) std::copy(yOut.begin(), yOut.end(), y);
		const double loss = lossFn(yOut.data(), dy.data());
		runBackward(knobs, grad);
		return loss;
	}

private:
	Layer L_[NL];
	Layout lo;
	long T;
	const float* W = nullptr;
	float rech[C], grech[C];
	std::vector<float> hw, ghw;
	float hbias = 0, ghbias = 0, headScale = 1, gscale = 0;
	std::vector<float> in, yRaw, yOut, dy, abuf, skip, dskip, dx, da, tmp;

	void load(const float* w) {
		W = w;
		for (int j = 0; j < C; j++) rech[j] = w[lo.rech + j];
		for (int l = 0; l < NL; l++) {
			Layer& L = L_[l];
			const auto& o = lo.l[l];
			const int K = KERNEL[l];
			for (int i = 0; i < C; i++)
				for (int j = 0; j < C; j++) {
					for (int k = 0; k < K; k++) {
						const float v = w[o.conv + static_cast<size_t>(i * C + j) * K + k];
						L.wf[(k * C + j) * C + i] = v;
						L.wt[((K - 1 - k) * C + i) * C + j] = v;
					}
					L.l1f[j * C + i] = L.l1t[i * C + j] = w[o.l1 + i * C + j];
				}
			for (int i = 0; i < C; i++) {
				L.mix[i] = w[o.mix + i];
				L.bias[i] = w[o.convb + i];
				L.l1b[i] = w[o.l1b + i];
			}
		}
		for (int k = 0; k < HK; k++)
			for (int j = 0; j < C; j++) hw[k * C + j] = w[lo.head + j * HK + k];
		hbias = w[lo.head + HK * C];
		headScale = w[lo.total - 1];
	}

	void zeroGrad() {
		std::fill(ghw.begin(), ghw.end(), 0.f);
		ghbias = gscale = 0;
		for (int j = 0; j < C; j++) grech[j] = 0;
		for (auto& L : L_) {
			std::fill(L.gwf.begin(), L.gwf.end(), 0.f);
			std::fill(L.gl1.begin(), L.gl1.end(), 0.f);
			for (int i = 0; i < C; i++) L.gmix[i] = L.gbias[i] = L.gl1b[i] = L.dg[i] = L.db[i] = 0;
		}
	}

	// FiLM: gamma/beta = Linear(knobs)
	void control(const float* knobs) {
		const int P = lo.P;
		for (int l = 0; l < NL; l++) {
			Layer& L = L_[l];
			for (int r = 0; r < 2 * C; r++) {
				float v = W[lo.l[l].filmb + r];
				for (int p = 0; p < P; p++) v += W[lo.l[l].film + static_cast<size_t>(r) * P + p] * knobs[p];
				if (r < C) L.gamma[r] = v;
				else L.beta[r - C] = v;
			}
		}
	}

	static void filmAct(const float* gm, const float* bt, const float* mix, const float* __restrict in,
	                    float* __restrict hpre, float* __restrict a, float* __restrict sk, long n) {
		V g[R], b[R], m[R];
		KN::col(g, gm);
		KN::col(b, bt);
		KN::col(m, mix);
		const V slope = KN::set1(SLOPE);
		long t = 0;
		for (; t + S <= n; t += S) {
			const V x = KN::scal(in + t);
			for (int r = 0; r < R; r++) {
				const long k = t * C + r * VW;
				const V h = KN::load(hpre + k) + m[r] * x;
				KN::store(hpre + k, h);
				V v = h * g[r] + b[r];
				v = v < V{} ? v * slope : v;
				KN::store(a + k, v);
				KN::store(sk + k, KN::load(sk + k) + v);
			}
		}
		for (; t < n; t++)
			for (int c = 0; c < C; c++) {
				const long k = t * C + c;
				const float h = hpre[k] + mix[c] * in[t];
				hpre[k] = h;
				float v = h * gm[c] + bt[c];
				v = v < 0.f ? SLOPE * v : v;
				a[k] = v;
				sk[k] += v;
			}
	}

	static void filmBack(const float* gm, const float* __restrict da, const float* __restrict a,
	                     const float* __restrict hpre, const float* __restrict in, float* __restrict dh, float* dg,
	                     float* db, float* gmix, float* gbias, long n) {
		V g[R];
		KN::col(g, gm);
		V sg[R] = {}, sb[R] = {}, sm[R] = {}, so[R] = {};
		const V slope = KN::set1(SLOPE), one = KN::set1(1.f);
		long t = 0;
		for (; t + S <= n; t += S) {
			const V x = KN::scal(in + t);
			for (int r = 0; r < R; r++) {
				const long k = t * C + r * VW;
				const V v = KN::load(da + k) * (KN::load(a + k) < V{} ? slope : one);
				sg[r] += v * KN::load(hpre + k);
				sb[r] += v;
				const V d = v * g[r];
				KN::store(dh + k, d);
				sm[r] += d * x;
				so[r] += d;
			}
		}
		KN::addSum(dg, sg);
		KN::addSum(db, sb);
		KN::addSum(gmix, sm);
		KN::addSum(gbias, so);
		for (; t < n; t++)
			for (int c = 0; c < C; c++) {
				const long k = t * C + c;
				const float v = a[k] < 0.f ? SLOPE * da[k] : da[k];
				dg[c] += v * hpre[k];
				db[c] += v;
				const float d = v * gm[c];
				dh[k] = d;
				gmix[c] += d * in[t];
				gbias[c] += d;
			}
	}

	static void reAct(const float* gm, const float* bt, const float* __restrict hpre, float* __restrict a, long n) {
		V g[R], b[R];
		KN::col(g, gm);
		KN::col(b, bt);
		const V slope = KN::set1(SLOPE);
		long t = 0;
		for (; t + S <= n; t += S)
			for (int r = 0; r < R; r++) {
				V v = KN::load(hpre + t * C + r * VW) * g[r] + b[r];
				v = v < V{} ? v * slope : v;
				KN::store(a + t * C + r * VW, v);
			}
		for (; t < n; t++)
			for (int c = 0; c < C; c++) {
				float v = hpre[t * C + c] * gm[c] + bt[c];
				a[t * C + c] = v < 0.f ? SLOPE * v : v;
			}
	}

	template <int I> void fwdLayer(long c0, long n) {
		Layer& L = L_[I];
		float* h = L.hpre.data() + c0 * C;
		KN::template conv<KERNEL[I]>(h, L.x.data() + c0 * C, DILATION[I], L.wf.data(), L.bias, 0, n);
		filmAct(L.gamma, L.beta, L.mix, in.data() + c0, h, abuf.data(), skip.data() + (HK - 1 + c0) * C, n);
		if constexpr (I != NL - 1) {
			Layer& next = L_[I + 1];
			float* nx = next.x.data() + (pad(I + 1) + c0) * C;
			float* t = tmp.data();
			KN::template conv<1>(t, abuf.data(), 0, L.l1f.data(), L.l1b, 0, n);
			const float* xi = L.x.data() + (pad(I) + c0) * C;
			for (long k = 0; k < n * C; k++) nx[k] = xi[k] + t[k];
		}
	}

	template <int I> void bwdLayer(long c0, long n) {
		Layer& L = L_[I];
		reAct(L.gamma, L.beta, L.hpre.data() + c0 * C, abuf.data(), n);
		const float* ds = dskip.data() + (HK - 1 + c0) * C;
		const float* dap = ds;
		if constexpr (I != NL - 1) {
			KN::template conv<1>(da.data(), dx.data(), 0, L.l1t.data(), ds, 1, n);
			KN::template corr<1>(L.gl1.data(), dx.data(), abuf.data(), 0, n);
			V acc[R] = {};
			long t = 0;
			for (; t + S <= n; t += S)
				for (int r = 0; r < R; r++) acc[r] += KN::load(dx.data() + t * C + r * VW);
			KN::addSum(L.gl1b, acc);
			for (; t < n; t++)
				for (int c = 0; c < C; c++) L.gl1b[c] += dx[t * C + c];
			dap = da.data();
		}
		// dh[0] corresponds to sample c0: slide the lookahead of the later chunk up
		float* dh = L.dh.data();
		if (c0 + n < T) std::memmove(dh + n * C, dh, static_cast<size_t>(pad(I)) * C * sizeof(float));
		else std::fill(L.dh.begin(), L.dh.end(), 0.f);
		filmBack(L.gamma, dap, abuf.data(), L.hpre.data() + c0 * C, in.data() + c0, dh, L.dg, L.db, L.gmix,
		         L.gbias, n);
		KN::template corr<KERNEL[I]>(L.gwf.data(), dh, L.x.data() + c0 * C, DILATION[I], n);
		KN::template conv<KERNEL[I]>(dx.data(), dh, DILATION[I], L.wt.data(), dx.data(), 1, n);
	}

	template <size_t... I> void fwdAll(long c0, long n, std::index_sequence<I...>) { (fwdLayer<I>(c0, n), ...); }
	template <size_t... I> void bwdAll(long c0, long n, std::index_sequence<I...>) { (bwdLayer<NL - 1 - I>(c0, n), ...); }

	void runForward(const float* audio, const float* knobs) {
		control(knobs);
		std::copy(audio, audio + T, in.data());
		std::fill(skip.begin(), skip.end(), 0.f);
		const long CH = std::min(CHUNK, T);
		float* x0 = L_[0].x.data() + pad(0) * C;
		for (long c0 = 0; c0 < T; c0 += CH) {
			const long n = std::min(CH, T - c0);
			for (long t = c0; t < c0 + n; t++)
				for (int c = 0; c < C; c++) x0[t * C + c] = rech[c] * in[t];
			fwdAll(c0, n, std::make_index_sequence<NL>{});
		}
		for (long t = 0; t < T; t++) {
			float acc[C] = {0};
			const float* sk = skip.data() + t * C;
			for (int k = 0; k < HK; k++)
				for (int c = 0; c < C; c++) acc[c] += hw[k * C + c] * sk[k * C + c];
			float p = hbias;
			for (int c = 0; c < C; c++) p += acc[c];
			yRaw[t] = p;
			yOut[t] = p * headScale;
		}
	}

	void runBackward(const float* knobs, float* grad) {
		for (long t = 0; t < T; t++) {
			gscale += dy[t] * yRaw[t];
			dy[t] *= headScale;
		}
		std::fill(dskip.begin(), dskip.end(), 0.f);
		for (long c0 = 0; c0 < T; c0 += CHUNK) {
			const long n = std::min(CHUNK, T - c0);
			float gw[HK * C] = {0}, gb = 0;
			for (long t = c0; t < c0 + n; t++) {
				const float d = dy[t];
				gb += d;
				float* ds = dskip.data() + t * C;
				const float* sk = skip.data() + t * C;
				for (int k = 0; k < HK * C; k++) {
					ds[k] += hw[k] * d;
					gw[k] += sk[k] * d;
				}
			}
			for (int k = 0; k < HK * C; k++) ghw[k] += gw[k];
			ghbias += gb;
		}
		const long CH = std::min(CHUNK, T);
		for (long c0 = (T - 1) / CH * CH; c0 >= 0; c0 -= CH) {
			const long n = std::min(CH, T - c0);
			std::fill(dx.begin(), dx.begin() + n * C, 0.f);
			bwdAll(c0, n, std::make_index_sequence<NL>{});
			float s[C] = {0};
			for (long t = 0; t < n; t++)
				for (int c = 0; c < C; c++) s[c] += dx[t * C + c] * in[c0 + t];
			for (int c = 0; c < C; c++) grech[c] += s[c];
		}
		addGrad(knobs, grad);
	}

	void addGrad(const float* knobs, float* out) {
		const int P = lo.P;
		out[lo.total - 1] += gscale;
		for (int j = 0; j < C; j++) out[lo.rech + j] += grech[j];
		for (int l = 0; l < NL; l++) {
			Layer& L = L_[l];
			const auto& o = lo.l[l];
			const int K = KERNEL[l];
			for (int i = 0; i < C; i++)
				for (int j = 0; j < C; j++) {
					for (int k = 0; k < K; k++)
						out[o.conv + static_cast<size_t>(i * C + j) * K + k] += L.gwf[(k * C + j) * C + i];
					out[o.l1 + i * C + j] += L.gl1[j * C + i];
				}
			for (int i = 0; i < C; i++) {
				out[o.mix + i] += L.gmix[i];
				out[o.convb + i] += L.gbias[i];
				out[o.l1b + i] += L.gl1b[i];
			}
			for (int r = 0; r < 2 * C; r++) {
				const float d = r < C ? L.dg[r] : L.db[r - C];
				out[o.filmb + r] += d;
				for (int p = 0; p < P; p++) out[o.film + static_cast<size_t>(r) * P + p] += d * knobs[p];
			}
		}
		for (int k = 0; k < HK; k++)
			for (int j = 0; j < C; j++) out[lo.head + j * HK + k] += ghw[k * C + j];
		out[lo.head + HK * C] += ghbias;
	}
};

} // namespace

std::unique_ptr<Tier> makeTier(const Layout& lo, size_t T) {
	if (lo.C == 4) return std::make_unique<TierImpl<4>>(lo, T);
	if (lo.C == 8) return std::make_unique<TierImpl<8>>(lo, T);
	throw std::runtime_error("channel width " + std::to_string(lo.C) + " is not built (only 4 and 8)");
}

} // namespace pnam
