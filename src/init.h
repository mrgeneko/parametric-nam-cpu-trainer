// SPDX-License-Identifier: MIT
#pragma once
#include <vector>

#include "model.h"
#include "rng.h"

namespace pnam {
// Same initial values as constructing param_train.ParametricA2 with this torch generator state.
std::vector<float> initWeights(const Layout& lo, TorchRng& rng);
}
