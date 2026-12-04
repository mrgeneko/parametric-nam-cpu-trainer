// SPDX-License-Identifier: MIT
// Own checkpoint format (not a torch .pt): magic, JSON header, then raw little-endian float32 blobs.
#pragma once
#include <string>
#include <vector>

#include "json.h"
#include "optim.h"
#include "schedule.h"

namespace pnam {

using Weights = std::vector<std::vector<float>>; // per tier, ascending width

struct Checkpoint {
	long epoch = 0;
	int numParams = 0;
	std::vector<int> widths;
	Weights model;
	AdamW opt;
	Schedule sched;
	std::vector<double> bestEsr;
	std::vector<Weights> bestState; // per tier: whole-model snapshot at its best epoch; empty if none stored
	std::string torchRng, numpyRng;
	Json captureChain, args;
};

void saveCheckpoint(const std::string& path, const Checkpoint& c);
Checkpoint loadCheckpoint(const std::string& path);

} // namespace pnam
