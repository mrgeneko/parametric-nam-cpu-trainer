// SPDX-License-Identifier: MIT
// Independent re-implementations of the random streams param_train.py draws from, so that one seed gives the same
// initial weights, train/val split, crop positions and validation windows:
//   torch CPU generator (MT19937): uniform_, normal_, randint, randperm, random_
//   numpy legacy global state (MT19937): np.random.randint
//   numpy default_rng([a, b, c]) (SeedSequence + PCG64): Generator.integers
#pragma once
#include <cstddef>
#include <cstdint>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace pnam {

class TorchRng {
public:
	explicit TorchRng(uint64_t seed = 0) : mt_(static_cast<uint32_t>(seed)) {}
	uint32_t next32() { return static_cast<uint32_t>(mt_()); }
	uint64_t next64() {
		const uint64_t hi = next32();
		return (hi << 32) | next32();
	}
	// torch.empty((), dtype=int64).random_()
	int64_t randomInt64() { return static_cast<int64_t>(next64() & 0x7fffffffffffffffULL); }
	uint32_t below(uint32_t n) { return next32() % n; } // torch.randint(high=n) for n < 2^32
	std::vector<long> randperm(long n) {
		std::vector<long> r(n);
		for (long i = 0; i < n; i++) r[i] = i;
		for (long i = 0; i + 1 < n; i++) {
			const long z = next32() % static_cast<uint32_t>(n - i);
			std::swap(r[i], r[i + z]);
		}
		return r;
	}
	float uniform01() { return static_cast<float>(next32() & ((1u << 24) - 1)) * (1.0f / (1u << 24)); }
	void uniform(float* p, size_t n, double from, double to);
	void normal(float* p, size_t n, double mean, double std); // tensor.normal_
	std::string save() const {
		std::ostringstream s;
		s << mt_;
		return s.str();
	}
	void load(const std::string& text) {
		std::istringstream s(text);
		s >> mt_;
	}

private:
	std::mt19937 mt_;
	bool hasSpare_ = false; // torch's cached double normal sample (only drawn during model construction here)
	double spare_ = 0;
	double uniformDouble();
};

class NumpyRng {
public:
	explicit NumpyRng(uint32_t seed = 0) : mt_(seed) {}
	// np.random.randint(0, n), 0 < n <= 2^32
	uint32_t randint(uint32_t n) {
		const uint32_t rng = n - 1;
		if (rng == 0) return 0;
		uint32_t mask = rng;
		for (int s = 1; s < 32; s <<= 1) mask |= mask >> s;
		uint32_t v;
		do v = static_cast<uint32_t>(mt_()) & mask;
		while (v > rng);
		return v;
	}
	std::string save() const {
		std::ostringstream s;
		s << mt_;
		return s.str();
	}
	void load(const std::string& text) {
		std::istringstream s(text);
		s >> mt_;
	}

private:
	std::mt19937 mt_;
};

// numpy.random.default_rng(list of non-negative ints)
class NumpyPcg64 {
public:
	explicit NumpyPcg64(const std::vector<uint64_t>& entropy);
	// Generator.integers(0, n) for 0 < n <= 2^32
	uint32_t integers(uint32_t n);

private:
	uint64_t stateHi_, stateLo_, incHi_, incLo_;
	bool hasHalf_ = false;
	uint32_t half_ = 0;
	void advance();
	uint64_t next64();
	uint32_t next32();
};

} // namespace pnam
