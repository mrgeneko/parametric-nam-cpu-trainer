// SPDX-License-Identifier: MIT
#include "rng.h"

#include <cmath>

namespace pnam {

double TorchRng::uniformDouble() {
	return static_cast<double>(next64() & ((1ULL << 53) - 1)) * (1.0 / (1ULL << 53));
}

void TorchRng::uniform(float* p, size_t n, double from, double to) {
	const float a = static_cast<float>(from), b = static_cast<float>(to);
	for (size_t i = 0; i < n; i++) p[i] = uniform01() * (b - a) + a;
}

void TorchRng::normal(float* p, size_t n, double mean, double std) {
	constexpr double TWO_PI = 6.283185307179586476925286766559;
	const float m = static_cast<float>(mean), s = static_cast<float>(std);
	if (n >= 16) {
		auto fill16 = [&](float* d) {
			for (int j = 0; j < 8; j++) {
				const float u1 = 1.0f - d[j], u2 = d[j + 8];
				const float radius = std::sqrt(-2.0f * std::log(u1));
				const float theta = static_cast<float>(TWO_PI) * u2;
				d[j] = radius * std::cos(theta) * s + m;
				d[j + 8] = radius * std::sin(theta) * s + m;
			}
		};
		for (size_t i = 0; i < n; i++) p[i] = uniform01();
		for (size_t i = 0; i + 16 <= n; i += 16) fill16(p + i);
		if (n % 16) {
			float* d = p + n - 16;
			for (int i = 0; i < 16; i++) d[i] = uniform01();
			fill16(d);
		}
		return;
	}
	// small tensors: scalar Box-Muller on doubles; the second sample stays in the generator for the next call
	for (size_t i = 0; i < n; i++) {
		double z;
		if (hasSpare_) {
			z = spare_;
		} else {
			const double u1 = uniformDouble(), u2 = uniformDouble();
			const double rho = std::sqrt(-2.0 * std::log1p(-u2));
			z = rho * std::cos(TWO_PI * u1);
			spare_ = rho * std::sin(TWO_PI * u1);
		}
		hasSpare_ = !hasSpare_;
		p[i] = static_cast<float>(z * std + mean);
	}
}

namespace {

constexpr uint32_t INIT_A = 0x43b0d7e5, MULT_A = 0x931e8875, INIT_B = 0x8b51f9dd, MULT_B = 0x58f38ded;
constexpr uint32_t MIX_L = 0xca01f9dd, MIX_R = 0x4973f715;
constexpr int XSHIFT = 16;

uint32_t hashmix(uint32_t value, uint32_t& hashConst) {
	value ^= hashConst;
	hashConst *= MULT_A;
	value *= hashConst;
	value ^= value >> XSHIFT;
	return value;
}
uint32_t mix(uint32_t x, uint32_t y) {
	uint32_t r = MIX_L * x - MIX_R * y;
	r ^= r >> XSHIFT;
	return r;
}

// 64x64 -> 128 multiply without compiler-specific integer types
void mul128(uint64_t a, uint64_t b, uint64_t& hi, uint64_t& lo) {
	const uint64_t a0 = a & 0xffffffffu, a1 = a >> 32, b0 = b & 0xffffffffu, b1 = b >> 32;
	const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
	const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);
	lo = (mid << 32) | (p00 & 0xffffffffu);
	hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

} // namespace

NumpyPcg64::NumpyPcg64(const std::vector<uint64_t>& entropy) {
	std::vector<uint32_t> words;
	for (uint64_t v : entropy) {
		do {
			words.push_back(static_cast<uint32_t>(v));
			v >>= 32;
		} while (v);
	}
	uint32_t pool[4];
	uint32_t hc = INIT_A;
	for (size_t i = 0; i < 4; i++) pool[i] = hashmix(i < words.size() ? words[i] : 0, hc);
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 4; j++)
			if (i != j) pool[j] = mix(pool[j], hashmix(pool[i], hc));
	for (size_t i = 4; i < words.size(); i++)
		for (int j = 0; j < 4; j++) pool[j] = mix(pool[j], hashmix(words[i], hc));
	uint32_t out[8];
	uint32_t hb = INIT_B;
	for (int i = 0; i < 8; i++) {
		uint32_t v = pool[i % 4];
		v ^= hb;
		hb *= MULT_B;
		v *= hb;
		v ^= v >> XSHIFT;
		out[i] = v;
	}
	uint64_t s[4];
	for (int i = 0; i < 4; i++) s[i] = static_cast<uint64_t>(out[2 * i]) | (static_cast<uint64_t>(out[2 * i + 1]) << 32);
	// PCG64 srandom: state = 0, inc = (initseq << 1) | 1, step, state += initstate, step
	incHi_ = (s[2] << 1) | (s[3] >> 63);
	incLo_ = (s[3] << 1) | 1u;
	stateHi_ = stateLo_ = 0;
	advance();
	const uint64_t lo = stateLo_ + s[1];
	stateHi_ += s[0] + (lo < stateLo_ ? 1 : 0);
	stateLo_ = lo;
	advance();
}

void NumpyPcg64::advance() {
	constexpr uint64_t MH = 2549297995355413924ULL, ML = 4865540595714422341ULL;
	uint64_t hi, lo;
	mul128(stateLo_, ML, hi, lo);
	hi += stateHi_ * ML + stateLo_ * MH;
	const uint64_t nlo = lo + incLo_;
	stateHi_ = hi + incHi_ + (nlo < lo ? 1 : 0);
	stateLo_ = nlo;
}

uint64_t NumpyPcg64::next64() {
	advance();
	const uint64_t x = stateHi_ ^ stateLo_;
	const unsigned rot = static_cast<unsigned>(stateHi_ >> 58);
	return (x >> rot) | (x << ((64 - rot) & 63));
}

uint32_t NumpyPcg64::next32() {
	if (hasHalf_) {
		hasHalf_ = false;
		return half_;
	}
	const uint64_t v = next64();
	hasHalf_ = true;
	half_ = static_cast<uint32_t>(v >> 32);
	return static_cast<uint32_t>(v);
}

uint32_t NumpyPcg64::integers(uint32_t n) {
	const uint32_t rng = n - 1;
	if (rng == 0) return 0;
	if (rng == 0xffffffffu) return next32();
	// Lemire's rejection method
	uint64_t m = static_cast<uint64_t>(next32()) * n;
	uint32_t left = static_cast<uint32_t>(m);
	if (left < n) {
		const uint32_t threshold = (0xffffffffu - rng) % n;
		while (left < threshold) {
			m = static_cast<uint64_t>(next32()) * n;
			left = static_cast<uint32_t>(m);
		}
	}
	return static_cast<uint32_t>(m >> 32);
}

} // namespace pnam
