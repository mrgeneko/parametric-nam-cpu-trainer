// SPDX-License-Identifier: MIT
#include "spectral.h"

#include <algorithm>
#include <cmath>

namespace pnam {

namespace {

constexpr double EPS = 1e-12;

struct Matrix {
	size_t offset, rows, cols;
};

// weight tensors (out, in[, tap]) flattened to out x (in * tap), in the order torch wraps them
std::vector<Matrix> matrices(const Layout& lo) {
	std::vector<Matrix> m;
	const size_t C = lo.C;
	for (int i = 0; i < NL; i++) {
		m.push_back({lo.l[i].conv, C, C * KERNEL[i]});
		m.push_back({lo.l[i].mix, C, 1});
		m.push_back({lo.l[i].l1, C, C});
	}
	return m;
}

void normalize(std::vector<float>& x, float* out) {
	double s = 0;
	for (float v : x) s += static_cast<double>(v) * v;
	const float n = static_cast<float>(std::max(std::sqrt(s), EPS));
	for (size_t i = 0; i < x.size(); i++) out[i] = x[i] / n;
}

void powerIteration(const float* W, const Matrix& m, float* u, float* v) {
	std::vector<float> a(m.rows);
	for (size_t r = 0; r < m.rows; r++) {
		float s = 0;
		for (size_t c = 0; c < m.cols; c++) s += W[r * m.cols + c] * v[c];
		a[r] = s;
	}
	normalize(a, u);
	std::vector<float> b(m.cols, 0.f);
	for (size_t r = 0; r < m.rows; r++)
		for (size_t c = 0; c < m.cols; c++) b[c] += W[r * m.cols + c] * u[r];
	normalize(b, v);
}

float sigma(const float* W, const Matrix& m, const float* u, const float* v) {
	float s = 0;
	for (size_t r = 0; r < m.rows; r++) {
		float t = 0;
		for (size_t c = 0; c < m.cols; c++) t += W[r * m.cols + c] * v[c];
		s += u[r] * t;
	}
	return s;
}

} // namespace

void Spectral::init(const Layout& lo, const std::vector<float>& w, TorchRng& rng) {
	size_t total = 0;
	for (const auto& m : matrices(lo)) total += m.rows + m.cols;
	uv.assign(total, 0.f);
	float* p = uv.data();
	for (const auto& m : matrices(lo)) {
		std::vector<float> u(m.rows), v(m.cols);
		rng.normal(u.data(), u.size(), 0.0, 1.0);
		rng.normal(v.data(), v.size(), 0.0, 1.0);
		normalize(u, p);
		normalize(v, p + m.rows);
		for (int k = 0; k < 16; k++) powerIteration(w.data() + m.offset, m, p, p + m.rows);
		p += m.rows + m.cols;
	}
}

void Spectral::iterate(const Layout& lo, const std::vector<float>& w) {
	float* p = uv.data();
	for (const auto& m : matrices(lo)) {
		powerIteration(w.data() + m.offset, m, p, p + m.rows);
		p += m.rows + m.cols;
	}
}

std::vector<float> Spectral::apply(const Layout& lo, const std::vector<float>& w) const {
	std::vector<float> out = w;
	if (!on()) return out;
	const float* p = uv.data();
	for (const auto& m : matrices(lo)) {
		const float s = sigma(w.data() + m.offset, m, p, p + m.rows);
		for (size_t k = 0; k < m.rows * m.cols; k++) out[m.offset + k] = w[m.offset + k] / s;
		p += m.rows + m.cols;
	}
	return out;
}

void Spectral::chain(const Layout& lo, const std::vector<float>& w, std::vector<float>& grad) const {
	if (!on()) return;
	const float* p = uv.data();
	for (const auto& m : matrices(lo)) {
		const float *W = w.data() + m.offset, *u = p, *v = p + m.rows;
		float* g = grad.data() + m.offset;
		const float s = sigma(W, m, u, v);
		double dot = 0;
		for (size_t k = 0; k < m.rows * m.cols; k++) dot += static_cast<double>(g[k]) * W[k];
		const float f = static_cast<float>(dot / (static_cast<double>(s) * s));
		for (size_t r = 0; r < m.rows; r++)
			for (size_t c = 0; c < m.cols; c++) g[r * m.cols + c] = g[r * m.cols + c] / s - f * u[r] * v[c];
		p += m.rows + m.cols;
	}
}

} // namespace pnam
