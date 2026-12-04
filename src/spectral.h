// SPDX-License-Identifier: MIT
// torch.nn.utils.parametrizations.spectral_norm on every layer's conv, mixin and l1x1 weight of one tier.
// The trained weights stay unnormalised; the model runs on weight / sigma, sigma = u . W v.
#pragma once
#include <vector>

#include "model.h"
#include "rng.h"

namespace pnam {

// u and v of all wrapped matrices of one tier, one after another; empty = the tier is not wrapped
struct Spectral {
	std::vector<float> uv;
	bool on() const { return !uv.empty(); }
	// registration: draws u and v, then 16 power iterations (15 at construction, one when torch registers it)
	void init(const Layout& lo, const std::vector<float>& w, TorchRng& rng);
	// one power iteration per matrix, as every forward pass in training mode does
	void iterate(const Layout& lo, const std::vector<float>& w);
	// the weights the model runs on
	std::vector<float> apply(const Layout& lo, const std::vector<float>& w) const;
	// turns a gradient with respect to apply(w) into the gradient with respect to w
	void chain(const Layout& lo, const std::vector<float>& w, std::vector<float>& grad) const;
};

} // namespace pnam
