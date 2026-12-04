// SPDX-License-Identifier: MIT
// pnam-toy-dataset DIR [seconds]: a tiny synthetic dataset (noise and tones through a knob-dependent waveshaper),
// in the folder layout of a parametric-nam dataset. For tests only; it models no real device.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <random>
#include <string>

#include "audio_io.h"
#include "json.h"

int main(int argc, char** argv) {
	try {
		if (argc < 2 || argv[1][0] == '-') {
			std::fprintf(stderr, "usage: pnam-toy-dataset DIR [seconds]\n");
			return 2;
		}
		const std::filesystem::path dir = argv[1];
		const double seconds = argc > 2 ? std::atof(argv[2]) : 8.0;
		const long n = static_cast<long>(seconds * 48000);
		std::filesystem::create_directories(dir);
		std::mt19937 rng(1234);
		auto uni = [&] { return static_cast<double>(rng()) / 4294967296.0 * 2 - 1; };
		std::vector<float> in(n);
		double lp = 0, phase = 0;
		for (long t = 0; t < n; t++) {
			const double env = 0.1 + 0.6 * std::fabs(std::sin(t * 2 * 3.141592653589793 / 31000.0));
			lp += 0.35 * (uni() - lp);
			phase += 2 * 3.141592653589793 * (80 + 900.0 * (t % 48000) / 48000) / 48000;
			in[t] = static_cast<float>(env * (0.8 * lp + 0.4 * std::sin(phase)));
		}
		pnam::writeWavFloat((dir / "sweep.wav").string(), in, 48000);
		const double gains[3] = {0.1, 0.5, 0.9}, tones[2] = {0.25, 0.75};
		std::vector<float> out;
		std::string csv = "idx,Gain,Tone,ok,error\n";
		int idx = 0;
		for (double g : gains)
			for (double tone : tones) {
				double s = 0;
				for (long t = 0; t < n; t++) {
					const double x = std::tanh((1 + 8 * g) * in[t]);
					s += (0.15 + 0.8 * tone) * (x - s);
					out.push_back(static_cast<float>(0.5 * s));
				}
				csv += std::to_string(idx++) + "," + std::to_string(g) + "," + std::to_string(tone) + ",1,\n";
			}
		pnam::writeNpy((dir / "outputs.npy").string(), out, idx, n);
		pnam::writeFileAtomic((dir / "params.csv").string(), csv);
		pnam::writeFileAtomic((dir / "config.json").string(),
		                      "{\"circuit\": \"toy\", \"knobs\": [\"Gain\", \"Tone\"], \"bounds\": {\"Gain\": [0.1, 0.9], "
		                      "\"Tone\": [0.25, 0.75]}, \"input_level_dbu\": -0.8, \"gear_make\": \"toy\", "
		                      "\"capture_chain\": null}\n");
		return 0;
	} catch (const std::exception& e) {
		std::fprintf(stderr, "error: %s\n", e.what());
		return 1;
	}
}
