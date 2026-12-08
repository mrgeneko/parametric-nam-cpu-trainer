// SPDX-License-Identifier: MIT
// The learning-rate schedules param_train.py uses: CosineAnnealingWarmRestarts (open-ended, --epochs 0) with its
// early-restart / cycle-cap / ceiling-decay helpers, and CosineAnnealingLR (fixed --epochs).
#pragma once
#include <string>

#include "optim.h"

namespace pnam {

struct Schedule {
	static constexpr double RESTART_FLOOR_MIN_RATIO = 10.0;
	bool openEnded = false;
	long t0 = 50, tMult = 2, tMax = 100;
	double gamma = 0; // > 0: ExponentialLR, lr *= gamma each epoch (a fixed --epochs run)
	long tCur = 0, tI = 50, lastEpoch = 0;
	double baseLr[2] = {0, 0};
	double lastLr[2] = {0, 0};

	// both start from the optimiser's initialLr
	void start(AdamW& opt);
	// once per epoch, after validation
	void step(AdamW& opt);
	// restart now if the rate just set is below `floor`; returns completed epochs, or 0
	long earlyRestartAtFloor(AdamW& opt, double floor);
	bool capCycle(long maxPeriod);
	// set the optimiser's rates from the position and baseLr (used on resume)
	void applyLr(AdamW& opt);
};

struct CapResult { long value = 0; std::string notice, error; };
CapResult resolveRestartMaxPeriod(bool given, long requested, long restartPeriod, long restartMult);
struct StaleResult { long cycles = 0, epochs = 0; std::string notice; };
StaleResult resolveStaleRules(bool cyclesGiven, long cycles, bool epochsGiven, long epochs, long maxPeriod);

} // namespace pnam
