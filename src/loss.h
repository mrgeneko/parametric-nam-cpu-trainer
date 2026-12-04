// SPDX-License-Identifier: MIT
// param_train.ParamLoss with gradient. Main term: per-example ESR on pre-emphasised audio (denominator floored at
// floor x batch-mean target energy + 1e-12), or MSE. Plus mrstftWeight x mean over three STFT sizes of the L1
// distance between linear magnitudes (sqrt(max(power, 1e-8)), periodic Hann, centred, reflect padding).
// All batch reductions are means.
#pragma once
#include <vector>

namespace pnam {

struct LossConfig {
	bool mse = false;
	float preEmph = 0.85f;
	float floor = 0.05f;
	float mrstftWeight = 0.1f;
};

constexpr int NRES = 3;

struct Target {
	std::vector<float> raw, pre, mag[NRES];
	double energy = 0;    // of the pre-emphasised target
	double rawEnergy = 0; // of the target itself (validation ESR)
};

// One per thread.
class LossWork {
public:
	LossWork();
	~LossWork();
	LossWork(const LossWork&) = delete;
	LossWork& operator=(const LossWork&) = delete;
	void prepare(const LossConfig& cfg, const float* target, long T, Target& out);
	// Returns this example's share of the batch loss; if grad is non-null writes d(batch loss)/dy.
	double eval(const LossConfig& cfg, const float* y, long T, const Target& tg, double meanEnergy, int B,
	            float* grad);

private:
	float *in_, *spec_, *work_;
	std::vector<float> pad_, gpad_;
	void reflectPad(const float* x, long T, long p);
	void frame(int r, long f);
};

} // namespace pnam
