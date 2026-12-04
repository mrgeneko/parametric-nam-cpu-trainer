// SPDX-License-Identifier: MIT
// The training run of param_train.py: split, sampling, epochs, validation, best tracking, schedule, checkpoints,
// export. The order of operations follows param_train.main(), including the order of random draws.
#include "trainer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>

#include "checkpoint.h"
#include "dataset.h"
#include "engine.h"
#include "export.h"
#include "init.h"
#include "schedule.h"

namespace pnam {

namespace {

std::atomic<bool> stopRequested{false};
namespace fs = std::filesystem;

constexpr int WIDTHS[2] = {4, 8};
constexpr const char* LABEL[2] = {"lite", "full"};
constexpr int NT = 2, FULL = 1;
constexpr double INF = std::numeric_limits<double>::infinity();

std::string format(const char* f, double v) {
	char b[64];
	std::snprintf(b, sizeof b, f, v);
	return b;
}

bool shouldStop(const std::string& ckptDir) {
	if (stopRequested) return true;
	if (!ckptDir.empty()) {
		const fs::path p = fs::path(ckptDir) / "STOP";
		std::error_code ec;
		if (fs::exists(p, ec)) {
			fs::remove(p, ec);
			std::fprintf(stderr, "[stop] STOP file found -- finishing up and exiting.\n");
			return true;
		}
	}
	return false;
}

// why two capture chains are incomparable, or "" if they agree ("unknown" matches anything)
std::string chainMismatch(const Json& a, const Json& b) {
	auto unknown = [](const Json& j) { return j.type == Json::String && j.str == "unknown"; };
	auto present = [](const Json& j) {
		return !(j.isNull() || (j.type == Json::Object && j.members.empty()) || (j.type == Json::Bool && !j.boolean));
	};
	if (unknown(a) || unknown(b)) return "";
	if (present(a) != present(b)) return "one dataset has a capture chain, the other does not";
	if (!present(a)) return "";
	for (const char* k : {"corner_hz", "order"}) {
		const Json *x = a.find(k), *y = b.find(k);
		const std::string sx = x ? x->dump() : "null", sy = y ? y->dump() : "null";
		if ((x && y) ? x->asNumber() != y->asNumber() : sx != sy) return std::string(k) + " differs: " + sx + " vs " + sy;
	}
	return "";
}

struct Run {
	Options opt;
	std::unique_ptr<Dataset> ds;
	std::unique_ptr<Engine> engine;
	std::vector<Layout> layouts;
	TorchRng torch;
	NumpyRng numpy;
	LossConfig loss;
	Weights model;
	AdamW adam;
	Schedule sched;
	std::vector<long> trainIdx, valIdx;
	std::unique_ptr<FixedWindows> windows;
	std::vector<double> bestEsr = std::vector<double>(NT, INF);
	std::vector<Weights> bestState = std::vector<Weights>(NT);
	Json captureChain;

	Batch emptyBatch(int B) const {
		Batch b;
		b.B = B;
		b.T = ds->cropLen();
		b.audio.assign(static_cast<size_t>(B) * b.T, 0.f);
		b.target = b.audio;
		b.knobs.assign(static_cast<size_t>(B) * ds->numParams(), 0.f);
		return b;
	}

	Batch makeBatch(const Crop* crops, int n) const {
		Batch b = emptyBatch(n);
		for (int e = 0; e < n; e++) ds->fill(b, e, crops[e].combo, crops[e].start);
		return b;
	}

	double trainEpoch(long epoch) {
		const long steps = opt.stepsPerEpoch;
		const int B = static_cast<int>(opt.batchSize);
		const auto plan = planTrainEpoch(*ds, trainIdx, steps * B, torch, numpy);
		std::vector<std::vector<float>> grad;
		double total = 0, window = 0;
		long windowStart = 0;
		for (long step = 0; step < steps; step++) {
			const Batch batch = makeBatch(&plan[step * B], B);
			const double l = engine->step(model, batch, loss, grad);
			if (opt.clipNorm > 0) clipGradNorm(grad, layouts, opt.clipNorm);
			adam.step(model, grad, layouts);
			total += l;
			window += l;
			if ((step + 1) % 10 == 0) {
				std::fprintf(stderr, "  [%3ld/%ld] step %ld/%ld  loss=%.6f\n", epoch, opt.epochs, step + 1, steps,
				             window / (step + 1 - windowStart));
				window = 0;
				windowStart = step + 1;
			}
		}
		return total / steps;
	}

	bool fixedWindows() const { return opt.fixedValWindows || ds->holdoutBlocks().size() > 0; }

	// param_train.validate: mean over batches and passes
	std::pair<double, std::vector<double>> validate() {
		const auto plan = planValidation(*ds, valIdx, opt.batchSize, opt.valPasses,
		                                 fixedWindows() ? windows.get() : nullptr, torch, numpy);
		double total = 0;
		std::vector<double> esr(NT, 0);
		for (const auto& crops : plan) {
			const EvalResult r = engine->evaluate(model, makeBatch(crops.data(), static_cast<int>(crops.size())), loss);
			for (int i = 0; i < NT; i++) {
				total += r.loss[i];
				esr[i] += r.esr[i];
			}
		}
		for (auto& e : esr) e /= plan.size();
		return {total / plan.size(), esr};
	}

	void writeNam(const Weights& w, const std::string& path) {
		writeFileAtomic(path, exportNam(*engine, w, ds->config, ds->input).dump());
	}

	Checkpoint checkpoint(long epoch) const {
		Checkpoint c;
		c.epoch = epoch;
		c.numParams = ds->numParams();
		c.widths.assign(WIDTHS, WIDTHS + NT);
		c.model = model;
		c.opt = adam;
		c.sched = sched;
		c.bestEsr = bestEsr;
		c.bestState = bestState;
		c.torchRng = torch.save();
		c.numpyRng = numpy.save();
		c.captureChain = captureChain;
		c.args = opt.toJson();
		return c;
	}

	std::string inCkptDir(const std::string& name) const { return (fs::path(opt.checkpointDir) / name).string(); }

	// best weights of every tier spliced into one model
	Weights compose() const {
		Weights w = model;
		for (int i = 0; i < NT; i++)
			if (!bestState[i].empty()) w[i] = bestState[i][i];
		return w;
	}
};

} // namespace

void requestStop() { stopRequested = true; }

int train(Options options) {
	Run run;
	run.opt = std::move(options);
	Options& opt = run.opt;

	const CapResult cap =
	    resolveRestartMaxPeriod(opt.restartMaxGiven, opt.restartMaxPeriod, opt.restartPeriod, opt.restartMult);
	if (!cap.error.empty()) throw std::runtime_error(cap.error);
	if (!cap.notice.empty()) std::fprintf(stderr, "  %s\n", cap.notice.c_str());
	opt.restartMaxPeriod = cap.value;
	const StaleResult stale = resolveStaleRules(opt.staleCyclesGiven, opt.staleCycles, opt.staleEpochsGiven,
	                                            opt.staleEpochs, opt.restartMaxPeriod);
	if (!stale.notice.empty()) std::fprintf(stderr, "  %s\n", stale.notice.c_str());
	opt.staleCycles = stale.cycles;
	opt.staleEpochs = stale.epochs;

	run.torch = TorchRng(static_cast<uint64_t>(opt.seed));
	run.numpy = NumpyRng(static_cast<uint32_t>(opt.seed));

	std::fprintf(stderr, "\nLoading dataset from %s ...\n", opt.dataset.c_str());
	run.ds = std::make_unique<Dataset>(opt.dataset, opt.cropLen, opt.holdoutFrac, opt.mmap);
	Dataset& ds = *run.ds;
	const long nCombos = ds.numCombos();
	const long floor = opt.valSplit > 0 ? static_cast<long>(std::ceil(1 / opt.valSplit)) : 1;
	if (!opt.repeatsGiven) opt.repeats = floor;
	else if (opt.valSplit > 0 && opt.repeats < floor) {
		std::fprintf(stderr, "  NOTE: --repeats %ld raised to %ld (1/val_split)\n", opt.repeats, floor);
		opt.repeats = floor;
	}
	const long nTotal = nCombos * opt.repeats;
	std::fprintf(stderr, "  %ld combos x repeats %ld; %ld steps per epoch\n", nCombos, opt.repeats, opt.stepsPerEpoch);
	if (!opt.modeledBy.empty()) ds.config.set("modeled_by", Json(opt.modeledBy));

	Split split = groupedRandomSplit(nTotal, nCombos, opt.valSplit, static_cast<uint64_t>(opt.seed));
	if (split.val.empty() && !split.train.empty()) {
		split.val.push_back(split.train.back());
		split.train.pop_back();
	}
	if (split.train.empty()) throw std::runtime_error("no training samples");
	run.trainIdx = std::move(split.train);
	run.valIdx = std::move(split.val);
	run.windows = std::make_unique<FixedWindows>(ds, static_cast<uint64_t>(opt.seed));
	std::fprintf(stderr, "  %ld total samples (%zu train, %zu val), %s validation windows\n", nTotal,
	             run.trainIdx.size(), run.valIdx.size(), run.fixedWindows() ? "fixed" : "random");

	std::string logCsv = opt.logCsv;
	if (!opt.checkpointDir.empty()) {
		fs::create_directories(opt.checkpointDir);
		if (logCsv.empty()) logCsv = run.inCkptDir("metrics.csv");
	}
	if (const auto parent = fs::path(opt.output).parent_path(); !parent.empty() && !fs::is_directory(parent))
		throw std::runtime_error("output directory does not exist: " + parent.string());

	for (int w : WIDTHS) run.layouts.emplace_back(w, ds.numParams());
	for (const auto& lo : run.layouts) run.model.push_back(initWeights(lo, run.torch));
	std::fprintf(stderr, "\nModel: widths 4 (%zu weights) and 8 (%zu weights), %d params\n", run.layouts[0].total,
	             run.layouts[1].total, ds.numParams());
	const long threads = opt.threads ? opt.threads : std::max(1u, std::thread::hardware_concurrency());
	run.engine = std::make_unique<Engine>(run.layouts, static_cast<int>(threads));
	std::fprintf(stderr, "Device: cpu, %ld threads\n", threads);

	run.adam.init(run.layouts);
	run.adam.initialLr[0] = opt.lr;
	run.adam.initialLr[1] = opt.lr * opt.filmLrMult;

	const Json* cc = ds.config.find("capture_chain");
	run.captureChain = cc ? *cc : Json("unknown");

	const bool openEnded = opt.epochs == 0;
	run.sched.openEnded = openEnded;
	run.sched.t0 = opt.restartPeriod;
	run.sched.tMult = opt.restartMult;
	run.sched.tMax = openEnded ? 1 : opt.epochs;
	run.sched.start(run.adam);

	long startEpoch = 1;
	if (!opt.resume.empty()) {
		std::fprintf(stderr, "Resuming from %s ...\n", opt.resume.c_str());
		Checkpoint c = loadCheckpoint(opt.resume);
		if (c.numParams != ds.numParams() || c.widths != std::vector<int>(WIDTHS, WIDTHS + NT))
			throw std::runtime_error("checkpoint does not fit this model (widths or knob count differ)");
		if (const std::string why = chainMismatch(c.captureChain, run.captureChain); !why.empty())
			throw std::runtime_error("capture-chain mismatch between checkpoint and dataset: " + why);
		if (c.sched.openEnded != openEnded)
			throw std::runtime_error("cannot resume across open-ended (--epochs 0) and fixed-epoch runs");
		if (!openEnded && c.sched.tMax != opt.epochs)
			throw std::runtime_error("a fixed-epoch run can only be resumed with the same --epochs (" +
			                         std::to_string(c.sched.tMax) + ")");
		run.model = c.model;
		run.adam = c.opt;
		run.sched = c.sched;
		run.sched.tMult = opt.restartMult;
		run.sched.t0 = opt.restartPeriod;
		run.bestEsr = c.bestEsr;
		run.bestState = c.bestState;
		run.bestState.resize(NT);
		run.torch.load(c.torchRng);
		run.numpy.load(c.numpyRng);
		startEpoch = c.epoch + 1;
		if (openEnded) {
			run.sched.capCycle(opt.restartMaxPeriod);
			for (int k = 0; k < 2; k++) run.sched.baseLr[k] = run.adam.initialLr[k];
			run.sched.applyLr(run.adam);
		}
		const Json* was = c.args.find("fixed_val_windows");
		if (was && was->boolean != opt.fixedValWindows)
			std::fprintf(stderr, "  WARNING: --fixed-val-windows changed; stored best ESRs were measured on different "
			                     "windows and are kept.\n");
		std::fprintf(stderr, "  Resumed at epoch %ld, best ESR (full) %.6f\n", c.epoch, run.bestEsr[FULL]);
	}

	run.loss.mse = opt.loss == "mse";
	run.loss.preEmph = run.loss.mse ? 0.85f : static_cast<float>(opt.preEmph);
	run.loss.floor = static_cast<float>(opt.esrFloor);
	run.loss.mrstftWeight = static_cast<float>(opt.mrstftWeight);

	if (openEnded)
		std::fprintf(stderr, "\nTraining open-ended. Stop with: touch %s (or SIGINT/SIGTERM).\n",
		             opt.checkpointDir.empty() ? "STOP" : run.inCkptDir("STOP").c_str());
	else
		std::fprintf(stderr, "\nTraining %ld epochs ...\n", opt.epochs);

	std::ofstream log;
	if (!logCsv.empty()) {
		std::error_code ec;
		const bool needsHeader = opt.resume.empty() || !(fs::exists(logCsv, ec) && fs::file_size(logCsv, ec) > 0);
		log.open(logCsv, std::ios::binary | (opt.resume.empty() ? std::ios::trunc : std::ios::app));
		if (!log) throw std::runtime_error("cannot write " + logCsv);
		if (needsHeader)
			log << "epoch,train_loss,val_loss,val_esr_w4,val_esr_w8,lr,elapsed_s,cycle_t_cur,cycle_t_i,eta_max\r\n";
	}

	const auto t0 = std::chrono::steady_clock::now();
	long epoch = startEpoch - 1, completed = 0, staleCycles = 0, staleEpochs = 0;
	bool cycleImproved = false, autoStop = false;
	while (true) {
		epoch++;
		if (!openEnded && epoch > opt.epochs) break;
		const auto epochStart = std::chrono::steady_clock::now();
		const double trainLoss = run.trainEpoch(epoch);
		const double secPerStep =
		    std::chrono::duration<double>(std::chrono::steady_clock::now() - epochStart).count() / opt.stepsPerEpoch;
		const auto [valLoss, esr] = run.validate();
		run.sched.step(run.adam);
		const long nominal = run.sched.tI;
		const long early = openEnded ? run.sched.earlyRestartAtFloor(run.adam, opt.restartLrFloor) : 0;
		if (early)
			std::fprintf(stderr, "  [restart] early: lr below %g after %ld of %ld cycle epochs\n", opt.restartLrFloor,
			             early, nominal);

		bool isNew[NT] = {false, false}, anyNew = false;
		for (int i = 0; i < NT; i++) {
			if (!(esr[i] < run.bestEsr[i])) continue;
			run.bestEsr[i] = esr[i];
			run.bestState[i] = run.model;
			isNew[i] = anyNew = true;
			if (!opt.checkpointDir.empty()) {
				Checkpoint c = run.checkpoint(epoch);
				c.bestState.clear(); // as param_train's best files: model, optimiser, schedule, best values
				c.bestState.resize(NT);
				saveCheckpoint(run.inCkptDir(i == FULL ? "best.ckpt" : "best_lite.ckpt"), c);
			}
			run.writeNam(run.bestState[i], namVariant(opt.output, std::string("best_") + LABEL[i]));
		}
		if (anyNew) {
			cycleImproved = true;
			staleEpochs = 0;
			if (!opt.checkpointDir.empty() && !run.bestState[0].empty() && !run.bestState[1].empty())
				run.writeNam(run.compose(), namVariant(opt.output, "optimal"));
		} else {
			staleEpochs++;
		}

		const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		const double lrNow = run.sched.lastLr[0];
		std::fprintf(stderr, "  [%4ld/%s]  train=%.6f  val_loss=%.6f  ESR[w4=%.6f%s  w8=%.6f%s]  lr=%.2e  (%.2fh, %.3f s/step)\n",
		             epoch, openEnded ? "inf" : std::to_string(opt.epochs).c_str(), trainLoss, valLoss, esr[0],
		             isNew[0] ? "*" : "", esr[1], isNew[1] ? "*" : "", lrNow, elapsed / 3600,
		             secPerStep);
		if (log.is_open()) {
			log << epoch << ',' << format("%.8f", trainLoss) << ',' << format("%.8f", valLoss) << ','
			    << format("%.8f", esr[0]) << ',' << format("%.8f", esr[1]) << ',' << format("%.2e", lrNow) << ','
			    << format("%.1f", elapsed) << ',';
			if (openEnded) log << run.sched.tCur << ',' << run.sched.tI << ',';
			else log << ",,";
			log << format("%.3e", run.adam.initialLr[0]) << "\r\n";
			log.flush();
		}
		if (!opt.checkpointDir.empty()) saveCheckpoint(run.inCkptDir("latest.ckpt"), run.checkpoint(epoch));
		completed++;

		const bool cycleEnded = openEnded && run.sched.tCur == 0;
		if (cycleEnded && opt.restartDecay != 1.0) {
			const double len = early ? static_cast<double>(early)
			                         : static_cast<double>(run.sched.tI) / std::max(1L, opt.restartMult);
			const double f = std::pow(opt.restartDecay, len / opt.restartPeriod);
			for (int k = 0; k < 2; k++) {
				run.adam.initialLr[k] *= f;
				run.sched.baseLr[k] = run.adam.initialLr[k];
			}
			std::fprintf(stderr, "  [restart] cycle_len=%.0f  decay_factor=%.4f  eta_max[0] -> %.3e\n", len, f,
			             run.adam.initialLr[0]);
		}
		if (cycleEnded) run.sched.capCycle(opt.restartMaxPeriod);
		if (cycleEnded && !opt.checkpointDir.empty() && opt.cycleCheckpoints)
			saveCheckpoint(run.inCkptDir("cycle_" + std::to_string(epoch) + ".ckpt"), run.checkpoint(epoch));

		if (cycleEnded) {
			staleCycles = cycleImproved ? 0 : staleCycles + 1;
			std::fprintf(stderr, "  [cycle end @ epoch %ld] %s -- next cycle %ld ep\n", epoch,
			             cycleImproved ? "new best(s) this cycle" : "no improvement", run.sched.tI);
			cycleImproved = false;
			if (opt.staleCycles > 0 && staleCycles >= opt.staleCycles) {
				std::fprintf(stderr, "[stop] %ld consecutive cycles without a new best.\n", opt.staleCycles);
				autoStop = true;
			}
		}
		if (openEnded && opt.staleEpochs > 0 && !autoStop && staleEpochs >= opt.staleEpochs) {
			std::fprintf(stderr, "[stop] %ld consecutive epochs without a new best.\n", opt.staleEpochs);
			autoStop = true;
		}
		if (openEnded && (autoStop || shouldStop(opt.checkpointDir))) break;
	}

	const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	std::fprintf(stderr, "\nTraining finished (%.0fs, %.1fs/epoch, %ld epochs)\n", elapsed,
	             elapsed / std::max(1L, completed), completed);
	std::fprintf(stderr, "Best validation ESR by tier: w4 %.6f, w8 %.6f\n", run.bestEsr[0], run.bestEsr[1]);

	if (!run.bestState[0].empty())
		run.writeNam(run.bestState[0], namVariant(opt.output, "best_lite"));
	if (!run.bestState[FULL].empty()) {
		// each tier's own best-epoch weights
		Weights w = run.bestState[FULL];
		if (!run.bestState[0].empty()) w[0] = run.bestState[0][0];
		run.model = w;
		std::fprintf(stderr, "  Composed best-of-every-tier container\n");
	}
	std::fprintf(stderr, "\nExporting to %s ...\n", opt.output.c_str());
	run.writeNam(run.model, opt.output);
	std::fprintf(stderr, "Done. Model saved to %s\n", opt.output.c_str());
	return 0;
}

} // namespace pnam
