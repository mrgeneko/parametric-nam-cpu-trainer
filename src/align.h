// SPDX-License-Identifier: MIT
// A check, not a correction: where does the device's response to the input start in the target?
#pragma once
#include <optional>
#include <vector>

namespace pnam {

// Samples by which y lags x (negative: y leads), taken from the onset of the linear impulse response from x to y,
// estimated over the whole recording. Empty if no response stands out from the estimation noise, or the recording is
// too short. Lags beyond about +-16000 samples are not seen.
std::optional<long> estimateLag(const std::vector<float>& x, const std::vector<float>& y);

} // namespace pnam
