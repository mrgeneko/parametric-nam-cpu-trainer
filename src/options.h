// SPDX-License-Identifier: MIT
// Command line, mirroring param_train.py's. Anything not implemented is an error.
#pragma once
#include <string>
#include <vector>

#include "json.h"

namespace pnam {

struct Options {
	std::string dataset, output, checkpointDir, resume, logCsv, modeledBy;
	long epochs = 100;
	long restartPeriod = 50, restartMult = 2;
	long restartMaxPeriod = 0; bool restartMaxGiven = false;
	double restartDecay = 0.97;
	long staleCycles = 0; bool staleCyclesGiven = false;
	long staleEpochs = 0; bool staleEpochsGiven = false;
	long batchSize = 16;
	double lr = 3e-4, filmLrMult = 5.0;
	long cropLen = 44100, stepsPerEpoch = 50;
	long repeats = 0; bool repeatsGiven = false;
	double holdoutFrac = 0.1, valSplit = 0.05, restartLrFloor = 1e-6;
	bool fixedValWindows = false;
	long valPasses = 4;
	std::string loss = "esr";
	double preEmph = 0.85, esrFloor = 0.05, mrstftWeight = 0.1;
	long seed = 42;
	double clipNorm = 1.0;
	bool cycleCheckpoints = true, mmap = true;
	long threads = 0;
	bool help = false;
	Json toJson() const;
};

// throws std::runtime_error on anything unknown, unsupported or malformed
Options parseOptions(const std::vector<std::string>& args);
std::string usageText();

} // namespace pnam
