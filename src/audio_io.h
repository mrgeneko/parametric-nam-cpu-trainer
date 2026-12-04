// SPDX-License-Identifier: MIT
// WAV and NPY, the two binary formats of a parametric-nam dataset. Little-endian hosts only.
#pragma once
#include <string>
#include <vector>

namespace pnam {
// mono float32 (channels averaged), samples at their native level; integer PCM is scaled by 2^-(bits-1)
std::vector<float> readWav(const std::string& path, int* sampleRate = nullptr);
void writeWavFloat(const std::string& path, const std::vector<float>& x, int sampleRate);

struct NpyHeader { size_t rows = 0, cols = 0, offset = 0; };
// 2-D, C order, '<f4'
NpyHeader parseNpy(const char* data, size_t size, const std::string& what);
void writeNpy(const std::string& path, const std::vector<float>& x, size_t rows, size_t cols);
} // namespace pnam
