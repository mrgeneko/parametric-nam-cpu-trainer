// SPDX-License-Identifier: MIT
#include "optim.h"

#include <algorithm>
#include <cmath>

namespace pnam {

void AdamW::init(const std::vector<Layout>& tiers) {
	steps = 0;
	m.clear();
	v.clear();
	for (const auto& lo : tiers) {
		m.emplace_back(lo.total, 0.f);
		v.emplace_back(lo.total, 0.f);
	}
}

void AdamW::step(std::vector<std::vector<float>>& w, const std::vector<std::vector<float>>& g,
                 const std::vector<Layout>& tiers, const std::vector<char>& frozen) {
	steps++;
	const double bc1 = 1 - std::pow(BETA1, steps), bc2 = 1 - std::pow(BETA2, steps);
	const float b1 = static_cast<float>(BETA1), b2 = static_cast<float>(BETA2);
	const float c1 = static_cast<float>(1 - BETA1), c2 = static_cast<float>(1 - BETA2);
	const float sqrtBc2 = static_cast<float>(std::sqrt(bc2)), eps = static_cast<float>(EPS);
	for (size_t i = 0; i < tiers.size(); i++) {
		if (!frozen.empty() && frozen[i]) continue;
		const auto film = tiers[i].filmMask();
		const auto live = tiers[i].trainableMask();
		float decay[2], stepSize[2];
		for (int k = 0; k < 2; k++) {
			decay[k] = static_cast<float>(1 - lr[k] * WEIGHT_DECAY);
			stepSize[k] = static_cast<float>(-lr[k] / bc1);
		}
		for (size_t p = 0; p < tiers[i].total; p++) {
			if (!live[p]) continue;
			const int k = film[p];
			const float gr = g[i][p];
			w[i][p] *= decay[k];
			m[i][p] = b1 * m[i][p] + c1 * gr;
			v[i][p] = b2 * v[i][p] + c2 * gr * gr;
			const float denom = std::sqrt(v[i][p]) / sqrtBc2 + eps;
			w[i][p] += stepSize[k] * m[i][p] / denom;
		}
	}
}

std::vector<double> clipGradNorm(std::vector<std::vector<float>>& grad, const std::vector<Layout>& tiers, double maxNorm,
                                 bool perTier, const std::vector<char>& frozen) {
	auto isFrozen = [&](size_t i) { return !frozen.empty() && frozen[i]; };
	auto addSquares = [&](size_t i, double& sum) {
		const auto live = tiers[i].trainableMask();
		for (size_t p = 0; p < grad[i].size(); p++)
			if (live[p]) sum += static_cast<double>(grad[i][p]) * grad[i][p];
	};
	auto scale = [&](size_t i, double norm) {
		const double coef = maxNorm / (norm + 1e-6);
		const float c = static_cast<float>(std::min(coef, 1.0)); // a NaN norm stays NaN, as in torch
		for (auto& x : grad[i]) x *= c;
	};
	std::vector<double> norms;
	double sum = 0;
	for (size_t i = 0; i < tiers.size(); i++) {
		if (perTier) sum = 0;
		if (!isFrozen(i)) addSquares(i, sum);
		if (perTier) {
			norms.push_back(std::sqrt(sum));
			scale(i, norms.back());
		}
	}
	if (!perTier) {
		norms.push_back(std::sqrt(sum));
		for (size_t i = 0; i < tiers.size(); i++) scale(i, norms[0]);
	}
	return norms;
}

} // namespace pnam
