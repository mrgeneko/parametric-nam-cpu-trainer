// SPDX-License-Identifier: MIT
#include <csignal>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "options.h"
#include "trainer.h"

static void onSignal(int) { pnam::requestStop(); }

int main(int argc, char** argv) {
	try {
		const pnam::Options opt = pnam::parseOptions(std::vector<std::string>(argv + 1, argv + argc));
		if (opt.help) {
			std::fputs(pnam::usageText().c_str(), stdout);
			return 0;
		}
		// param_train installs these for open-ended runs only
		if (opt.epochs == 0) {
			std::signal(SIGINT, onSignal);
			std::signal(SIGTERM, onSignal);
		}
		return pnam::train(opt);
	} catch (const std::exception& e) {
		std::fprintf(stderr, "error: %s\n", e.what());
		return 1;
	}
}
