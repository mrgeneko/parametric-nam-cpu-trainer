// SPDX-License-Identifier: MIT
// torch.optim.AdamW (two parameter groups: other, FiLM) and torch.nn.utils.clip_grad_norm_ over flat tier vectors.
#pragma once
#include <vector>

#include "model.h"

namespace pnam {

struct AdamW {
	static constexpr double BETA1 = 0.9, BETA2 = 0.999, EPS = 1e-8, WEIGHT_DECAY = 1e-5;
	double lr[2] = {0, 0};        // current rate of group 0 (other) and 1 (FiLM)
	double initialLr[2] = {0, 0}; // SGDR peak of each group
	long steps = 0;               // updates applied
	std::vector<std::vector<float>> m, v; // per tier
	void init(const std::vector<Layout>& tiers);
	// weights without a gradient (the last layer's l1x1) are left untouched: no update, no decay
	void step(std::vector<std::vector<float>>& w, const std::vector<std::vector<float>>& g,
	          const std::vector<Layout>& tiers, const std::vector<char>& frozen = {});
};

// joint clip over every tier that is not frozen, or each tier on its own; returns the norm(s) before clipping.
// maxNorm may be infinite (norms only).
std::vector<double> clipGradNorm(std::vector<std::vector<float>>& grad, const std::vector<Layout>& tiers, double maxNorm,
                                 bool perTier = false, const std::vector<char>& frozen = {});

} // namespace pnam
