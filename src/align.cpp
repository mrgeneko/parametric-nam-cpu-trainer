// SPDX-License-Identifier: MIT
#include "align.h"

#include <algorithm>
#include <cmath>

#include "pffft.h"

namespace pnam {

std::optional<long> estimateLag(const std::vector<float>& x, const std::vector<float>& y) {
	const size_t len = std::min(x.size(), y.size());
	size_t n = 65536;
	while (n > 4096 && n > len) n /= 2;
	if (len < n) return std::nullopt;

	struct Buffer {
		float* p;
		explicit Buffer(size_t size) : p(static_cast<float*>(pffft_aligned_malloc(size * sizeof(float)))) {}
		~Buffer() { pffft_aligned_free(p); }
	};
	Buffer a(n), b(n), A(n), B(n), work(n);
	PFFFT_Setup* setup = pffft_new_setup(static_cast<int>(n), PFFFT_REAL);
	std::vector<double> sxx(n / 2), re(n / 2), im(n / 2);
	const double step = 2 * std::acos(-1.0) / static_cast<double>(n);
	for (size_t at = 0; at + n <= len; at += n / 2) {
		for (size_t i = 0; i < n; i++) {
			const float w = static_cast<float>(0.5 - 0.5 * std::cos(step * static_cast<double>(i)));
			a.p[i] = w * x[at + i];
			b.p[i] = w * y[at + i];
		}
		pffft_transform_ordered(setup, a.p, A.p, work.p, PFFFT_FORWARD);
		pffft_transform_ordered(setup, b.p, B.p, work.p, PFFFT_FORWARD);
		for (size_t k = 1; k < n / 2; k++) { // bin 0 holds DC and Nyquist; both are left out
			const double xr = A.p[2 * k], xi = A.p[2 * k + 1], yr = B.p[2 * k], yi = B.p[2 * k + 1];
			sxx[k] += xr * xr + xi * xi;
			re[k] += xr * yr + xi * yi;
			im[k] += xr * yi - xi * yr;
		}
	}
	// H = Sxy / Sxx, damped where the input has little energy
	double mean = 0;
	for (double v : sxx) mean += v;
	mean /= static_cast<double>(sxx.size());
	std::optional<long> lag;
	if (mean > 0) {
		A.p[0] = A.p[1] = 0;
		for (size_t k = 1; k < n / 2; k++) {
			const double d = sxx[k] + 1e-3 * mean;
			A.p[2 * k] = static_cast<float>(re[k] / d);
			A.p[2 * k + 1] = static_cast<float>(im[k] / d);
		}
		pffft_transform_ordered(setup, A.p, B.p, work.p, PFFFT_BACKWARD);
		const long N = static_cast<long>(n), reach = N / 4;
		const auto h = [&](long t) { return std::fabs(B.p[t < 0 ? t + N : t]); };
		long peak = 0;
		double energy = 0;
		for (long t = -reach; t <= reach; t++) {
			if (h(t) > h(peak)) peak = t;
			energy += static_cast<double>(h(t)) * h(t);
		}
		const double rms = std::sqrt(energy / static_cast<double>(2 * reach + 1));
		if (h(peak) > 10 * rms) {
			// the first sample of the response, not its largest: filters put the peak after the start
			long onset = std::max(-reach, peak - 256);
			while (h(onset) < 0.25f * h(peak)) onset++;
			lag = onset;
		}
	}
	pffft_destroy_setup(setup);
	return lag;
}

} // namespace pnam
