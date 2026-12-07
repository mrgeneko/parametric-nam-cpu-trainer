// SPDX-License-Identifier: MIT
#include "init.h"

#include <algorithm>
#include <cmath>

namespace pnam {

std::vector<float> initWeights(const Layout& lo, TorchRng& rng) {
	std::vector<float> w(lo.total, 0.f);
	const int C = lo.C, D = lo.D;
	// torch's Conv/Linear default: weight kaiming_uniform_(a=sqrt(5)), bias uniform(+-1/sqrt(fan_in))
	auto weight = [&](size_t off, size_t n, int fanIn) {
		const double a = std::sqrt(5.0);
		const double gain = std::sqrt(2.0 / (1 + a * a));
		const double bound = std::sqrt(3.0) * (gain / std::sqrt(static_cast<double>(fanIn)));
		rng.uniform(w.data() + off, n, -bound, bound);
	};
	auto bias = [&](size_t off, size_t n, int fanIn) {
		const double bound = 1.0 / std::sqrt(static_cast<double>(fanIn));
		rng.uniform(w.data() + off, n, -bound, bound);
	};
	if (lo.H) { // the encoder is built first
		weight(lo.enc1, static_cast<size_t>(lo.H) * lo.P, lo.P);
		bias(lo.enc1b, lo.H, lo.P);
		weight(lo.enc2, static_cast<size_t>(lo.H) * lo.H, lo.H);
		bias(lo.enc2b, lo.H, lo.H);
	}
	weight(lo.rech, C, 1);
	for (int i = 0; i < NL; i++) {
		const auto& l = lo.l[i];
		const int K = KERNEL[i];
		weight(l.conv, static_cast<size_t>(C) * C * K, C * K);
		bias(l.convb, C, C * K);
		weight(l.mix, C, 1);
		weight(l.l1, static_cast<size_t>(C) * C, C);
		bias(l.l1b, C, C);
		// FiLM: Linear default init (drawn, then overwritten), then normal_(std=0.1) weight and (1, 0) bias
		weight(l.film, static_cast<size_t>(2) * C * D, D);
		bias(l.filmb, 2 * C, D);
		rng.normal(w.data() + l.film, static_cast<size_t>(2) * C * D, 0.0, 0.1);
		std::fill(w.begin() + l.filmb, w.begin() + l.filmb + C, 1.f);
		std::fill(w.begin() + l.filmb + C, w.begin() + l.filmb + 2 * C, 0.f);
	}
	weight(lo.head, static_cast<size_t>(HEAD_KERNEL) * C, C * HEAD_KERNEL);
	bias(lo.head + static_cast<size_t>(HEAD_KERNEL) * C, 1, C * HEAD_KERNEL);
	w[lo.total - 1] = Layout::headScaleInit;
	return w;
}

} // namespace pnam
