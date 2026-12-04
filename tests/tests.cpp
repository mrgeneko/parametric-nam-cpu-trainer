// SPDX-License-Identifier: MIT
// pnam-tests GROUP FIXTURE_DIR TOY_DATASET_TOOL WORK_DIR
// Compares against values computed by PyTorch from param_train.py (tools/make_reference.py).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <thread>

#include "audio_io.h"
#include "checkpoint.h"
#include "dataset.h"
#include "engine.h"
#include "export.h"
#include "init.h"
#include "options.h"
#include "optim.h"
#include "schedule.h"
#include "trainer.h"

using namespace pnam;
namespace fs = std::filesystem;

static int failures = 0, checks = 0;
static std::string fixtures, toyTool, work;

static void check(bool ok, const std::string& what, double value, double limit) {
	std::printf("%s %-52s %.3g (limit %.3g)\n", ok ? "ok  " : "FAIL", what.c_str(), value, limit);
	checks++;
	if (!ok) failures++;
}
static void below(const std::string& what, double value, double limit) { check(value <= limit, what, value, limit); }

static std::vector<float> f32(const std::string& name) {
	const std::string s = readFile(fixtures + "/" + name + ".f32");
	std::vector<float> v(s.size() / 4);
	std::memcpy(v.data(), s.data(), s.size());
	return v;
}
static const Json& reference() {
	static const Json j = Json::parse(readFile(fixtures + "/reference.json"));
	return j;
}

static double relL2(const std::vector<float>& a, const std::vector<float>& b) {
	if (a.size() != b.size()) return 1e9;
	double d = 0, n = 0;
	for (size_t i = 0; i < a.size(); i++) {
		d += (double)(a[i] - b[i]) * (a[i] - b[i]);
		n += (double)b[i] * b[i];
	}
	return std::sqrt(d / std::max(n, 1e-300));
}
static double maxRel(double a, double b) { return std::fabs(a - b) / std::max(std::fabs(b), 1e-300); }

static Batch fixtureBatch(const Json& meta, bool quiet) {
	Batch b;
	b.B = (int)meta.at("B").asNumber();
	b.T = (long)meta.at("T").asNumber();
	b.audio = f32("batch_audio");
	b.target = f32(quiet ? "batch_target_quiet" : "batch_target");
	b.knobs = f32("batch_knobs");
	return b;
}
static std::vector<Layout> twoTiers(int P) { return {Layout(4, P), Layout(8, P)}; }
static std::vector<std::vector<float>> initModel(int P, uint64_t seed) {
	TorchRng rng(seed);
	std::vector<std::vector<float>> w;
	for (const auto& lo : twoTiers(P)) w.push_back(initWeights(lo, rng));
	return w;
}
static std::vector<std::vector<float>> fixtureModel() {
	return {f32("init_p2_w4"), f32("init_p2_w8")};
}

static void testModel() {
	const Json& meta = reference().at("batch");
	const Batch b = fixtureBatch(meta, false);
	Engine e(twoTiers(2), 2);
	const auto w = fixtureModel();
	for (int i = 0; i < 2; i++) {
		const std::string tier = i ? "w8" : "w4";
		std::vector<float> y;
		e.forward(i, w[i], b, y);
		below("output rel L2 vs float64 PyTorch " + tier, relL2(y, f32("output_" + tier)), 1e-6);
		// chunked rendering of a long signal equals one causal pass
		std::vector<float> longAudio;
		for (int r = 0; r < 40; r++) longAudio.insert(longAudio.end(), b.audio.begin(), b.audio.begin() + b.T);
		Batch one;
		one.B = 1;
		one.T = (long)longAudio.size();
		one.audio = longAudio;
		one.knobs = {b.knobs[0], b.knobs[1]};
		std::vector<float> whole;
		e.forward(i, w[i], one, whole);
		below("render() vs single pass rel L2 " + tier, relL2(e.render(i, w[i], longAudio, one.knobs), whole), 1e-6);
	}
}

static void testLoss() {
	const Json& meta = reference().at("batch");
	const auto w = fixtureModel();
	Engine e(twoTiers(2), 3), single(twoTiers(2), 1);
	for (const auto& [name, v] : meta.at("variants").members) {
		const Batch b = fixtureBatch(meta, v.at("quiet").boolean);
		LossConfig cfg;
		if (name == "mse") cfg.mse = true;
		if (name == "noemph") cfg.preEmph = 0;
		if (name == "nomrstft") cfg.mrstftWeight = 0;
		const EvalResult r = e.evaluate(w, b, cfg);
		std::vector<std::vector<float>> g, g1;
		const double total = e.step(w, b, cfg, g);
		double ref = 0;
		for (int i = 0; i < 2; i++) {
			const std::string tier = i ? "w8" : "w4";
			const double want = v.at("loss").items[i].asNumber();
			ref += want;
			below(name + " loss rel error " + tier, maxRel(r.loss[i], want), 2e-6);
			below(name + " ESR rel error " + tier, maxRel(r.esr[i], v.at("esr").items[i].asNumber()), 5e-6);
			below(name + " gradient rel L2 " + tier, relL2(g[i], f32("grad_" + name + "_" + tier)), 1e-5);
		}
		below(name + " summed step loss rel error", maxRel(total, ref), 2e-6);
		single.step(w, b, cfg, g1);
		check(g == g1, name + " gradients identical with 1 and 3 threads", g == g1 ? 0 : 1, 0);
	}
}

static void testInit() {
	for (const auto& c : reference().at("init").items) {
		const int P = (int)c.at("P").asNumber();
		const auto w = initModel(P, (uint64_t)c.at("seed").asNumber());
		for (int i = 0; i < 2; i++) {
			const std::string n = "init_p" + std::to_string(P) + (i ? "_w8" : "_w4");
			const auto ref = f32(n);
			double m = ref.size() == w[i].size() ? 0 : 1e9;
			for (size_t k = 0; m < 1e8 && k < ref.size(); k++) m = std::max(m, (double)std::fabs(ref[k] - w[i][k]));
			below(n + " max abs difference from torch init", m, 1e-6);
		}
	}
}

static void testRng() {
	const Json& r = reference();
	NumpyRng np(123);
	// reference draws are consecutive over the three ranges, in file order
	for (const auto& [n, values] : r.at("np_randint").members) {
		int bad = 0;
		for (const auto& v : values.items) bad += np.randint((uint32_t)std::stoul(n)) != (uint32_t)v.asNumber();
		below("np.random.randint(0," + n + ") mismatches", bad, 0);
	}
	for (const auto& c : r.at("default_rng").items) {
		std::vector<uint64_t> ent;
		for (const auto& v : c.at("entropy").items) ent.push_back((uint64_t)v.asNumber());
		NumpyPcg64 g(ent);
		const uint32_t n = (uint32_t)c.at("n").asNumber();
		int bad = 0;
		for (const auto& v : c.at("values").items) bad += g.integers(n) != (uint32_t)v.asNumber();
		below("default_rng.integers(0," + std::to_string(n) + ") mismatches", bad, 0);
	}
	for (const auto& c : r.at("split").items) {
		const long nc = (long)c.at("combos").asNumber(), rep = (long)c.at("repeats").asNumber();
		const Split s = groupedRandomSplit(nc * rep, nc, c.at("val_split").asNumber(), (uint64_t)c.at("seed").asNumber());
		auto same = [](const std::vector<long>& a, const Json& j) {
			if (a.size() != j.items.size()) return false;
			for (size_t i = 0; i < a.size(); i++)
				if (a[i] != (long)j.items[i].asNumber()) return false;
			return true;
		};
		const bool ok = same(s.train, c.at("train")) && same(s.val, c.at("val"));
		check(ok, "grouped_random_split " + std::to_string(nc) + "x" + std::to_string(rep), ok ? 0 : 1, 0);
	}
}

static void testOptim() {
	const Json& r = reference().at("adamw");
	const auto lo = twoTiers(2);
	auto w = fixtureModel();
	AdamW opt;
	opt.init(lo);
	opt.lr[0] = opt.initialLr[0] = 3e-4;
	opt.lr[1] = opt.initialLr[1] = 1.5e-3;
	double normErr = 0;
	for (int step = 0; step < (int)r.at("steps").asNumber(); step++) {
		std::vector<std::vector<float>> g;
		for (int t = 0; t < 2; t++) {
			g.emplace_back(lo[t].total);
			for (size_t i = 0; i < lo[t].total; i++)
				g[t][i] = (float)(std::sin((double)i * 0.37 + step + t) * (step % 3 ? 0.5 : 1e-4));
		}
		const double n = clipGradNorm(g, lo, 1.0);
		normErr = std::max(normErr, maxRel(n, r.at("norms").items[step].asNumber()));
		opt.step(w, g, lo);
	}
	below("gradient norm rel error (max over steps)", normErr, 1e-5);
	for (int i = 0; i < 2; i++) {
		const std::string tier = i ? "w8" : "w4";
		const auto ref = f32("adamw_" + tier);
		double m = 0;
		for (size_t k = 0; k < ref.size(); k++) m = std::max(m, (double)std::fabs(ref[k] - w[i][k]));
		below("weights after 20 AdamW steps, max abs diff " + tier, m, 2e-6);
	}
}

static void testSchedule() {
	const Json& r = reference();
	int n = 0;
	for (const auto& c : r.at("schedule_open").items) {
		auto num = [&](const char* k) { return c.at(k).asNumber(); };
		AdamW opt;
		opt.initialLr[0] = num("lr");
		opt.initialLr[1] = 5 * num("lr");
		Schedule s;
		s.openEnded = true;
		s.t0 = (long)num("period");
		s.tMult = (long)num("mult");
		s.start(opt);
		double err = 0;
		int bad = 0;
		for (const auto& row : c.at("rows").items) {
			s.step(opt);
			const long early = s.earlyRestartAtFloor(opt, num("floor"));
			err = std::max(err, maxRel(s.lastLr[0], row.items[0].asNumber()));
			err = std::max(err, maxRel(opt.lr[1], row.items[1].asNumber()));
			bad += s.tCur != (long)row.items[2].asNumber() || s.tI != (long)row.items[3].asNumber();
			err = std::max(err, maxRel(opt.initialLr[0], row.items[4].asNumber()));
			const bool ended = s.tCur == 0;
			if (ended && num("decay") != 1.0) {
				const double len = early ? (double)early : (double)s.tI / std::max(1L, s.tMult);
				const double f = std::pow(num("decay"), len / num("period"));
				for (int k = 0; k < 2; k++) s.baseLr[k] = opt.initialLr[k] = opt.initialLr[k] * f;
			}
			if (ended) s.capCycle((long)num("cap"));
		}
		below("SGDR run " + std::to_string(n) + " max LR rel error", err, 1e-12);
		below("SGDR run " + std::to_string(n++) + " T_cur/T_i mismatches", bad, 0);
	}
	const Json& f = r.at("schedule_fixed");
	AdamW opt;
	opt.initialLr[0] = opt.initialLr[1] = f.at("lr").asNumber();
	Schedule s;
	s.tMax = (long)f.at("epochs").asNumber();
	s.start(opt);
	double err = 0;
	for (const auto& row : f.at("rows").items) {
		s.step(opt);
		err = std::max(err, std::fabs(s.lastLr[0] - row.asNumber()));
	}
	below("fixed-epoch cosine max LR abs error", err, 1e-15);
}

static std::string toyDataset() {
	const std::string dir = work + "/toy";
	const std::string cmd = "\"" + toyTool + "\" \"" + dir + "\"";
	if (std::system(cmd.c_str()) != 0) throw std::runtime_error("toy dataset tool failed");
	return dir;
}
static Options runOptions(const Json& run, const std::string& dataset, const std::string& dir) {
	std::vector<std::string> args = {"--dataset", dataset, "--output", dir + "/m.param.nam", "--checkpoint-dir",
	                                 dir + "/ck", "--threads", "4"};
	for (const auto& a : run.at("args").items) args.push_back(a.asString());
	return parseOptions(args);
}

static void testSampling() {
	const std::string toy = toyDataset();
	for (const auto& [name, run] : reference().at("runs").members) {
		const Options o = runOptions(run, toy, work);
		const Dataset ds(toy, o.cropLen, o.holdoutFrac, true);
		TorchRng torch((uint64_t)o.seed);
		NumpyRng numpy((uint32_t)o.seed);
		for (const auto& lo : twoTiers(ds.numParams())) initWeights(lo, torch);
		const long repeats = (long)std::ceil(1 / o.valSplit);
		const Split s = groupedRandomSplit(ds.numCombos() * repeats, ds.numCombos(), o.valSplit, (uint64_t)o.seed);
		FixedWindows windows(ds, (uint64_t)o.seed);
		const bool fixed = o.fixedValWindows || !ds.holdoutBlocks().empty();
		std::vector<Crop> got;
		for (size_t epoch = 1; epoch < run.at("metrics").items.size(); epoch++) {
			const auto t = planTrainEpoch(ds, s.train, o.stepsPerEpoch * o.batchSize, torch, numpy);
			got.insert(got.end(), t.begin(), t.end());
			for (const auto& b : planValidation(ds, s.val, o.batchSize, o.valPasses, fixed ? &windows : nullptr, torch,
			                                    numpy))
				got.insert(got.end(), b.begin(), b.end());
		}
		const auto& ref = run.at("crops").items;
		long bad = std::labs((long)got.size() - (long)ref.size());
		for (size_t i = 0; i < std::min(got.size(), ref.size()); i++)
			bad += got[i].combo != (long)ref[i].items[0].asNumber() || got[i].start != (long)ref[i].items[1].asNumber();
		below(name + ": crops differing from param_train (of " + std::to_string(ref.size()) + ")", bad, 0);
	}
}

static void testExport() {
	const std::string toy = toyDataset();
	const Json& want = reference().at("export");
	const Dataset ds(toy, 4096, 0.1, true);
	Engine e(twoTiers(2), 4);
	const Json got = exportNam(e, fixtureModel(), ds.config, ds.input);
	// compare every field except the date and the weights; numbers to a relative tolerance
	int bad = 0, compared = 0;
	std::function<void(const Json&, const Json&, const std::string&)> cmp = [&](const Json& a, const Json& b,
	                                                                            const std::string& path) {
		if (path.find("/date") != std::string::npos) return;
		compared++;
		auto fail = [&] {
			std::printf("     differs: %s  ours %s  param_train %s\n", path.c_str(), a.dump().substr(0, 80).c_str(),
			            b.dump().substr(0, 80).c_str());
			bad++;
		};
		if (a.type != b.type) return fail();
		if (a.type == Json::Number) {
			if (std::fabs(a.number - b.number) > 1e-5 * std::max(1.0, std::fabs(b.number))) fail();
		} else if (a.type == Json::String) {
			if (a.str != b.str) fail();
		} else if (a.type == Json::Array) {
			if (a.items.size() != b.items.size()) return fail();
			for (size_t i = 0; i < a.items.size(); i++) cmp(a.items[i], b.items[i], path + "/" + std::to_string(i));
		} else if (a.type == Json::Object) {
			size_t na = 0;
			for (const auto& [k, v] : a.members) {
				if (k == "weights" && path.find("/model") != std::string::npos) continue;
				na++;
				if (const Json* o = b.find(k)) cmp(v, *o, path + "/" + k);
				else cmp(v, Json(), path + "/" + k);
			}
			if (na != b.members.size()) fail();
		}
	};
	cmp(got, want, "");
	below("export_nam fields differing (of " + std::to_string(compared) + ")", bad, 0);

	fs::create_directories(work);
	writeFileAtomic(work + "/x.param.nam", got.dump());
	const NamModel m = readNam(work + "/x.param.nam");
	check(m.weights == fixtureModel(), "weights round-trip exactly through the file", 0, 0);
}

// Ends an open-ended run the way a user does: touch STOP once metrics.csv holds `epochs` rows.
static int trainUntil(const Options& o, long epochs) {
	std::atomic<bool> done{false};
	std::thread watch([&] {
		const fs::path csv = fs::path(o.checkpointDir) / "metrics.csv";
		while (!done) {
			std::error_code ec;
			if (fs::exists(csv, ec) && (long)parseCsv(readFile(csv.string())).size() > epochs) {
				writeFileAtomic((fs::path(o.checkpointDir) / "STOP").string(), "");
				return;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
	});
	const int r = train(o);
	done = true;
	watch.join();
	return r;
}

static void testResume() {
	const std::string toy = toyDataset();
	auto options = [&](const std::string& dir, const std::string& resume) {
		fs::create_directories(dir + "/ck");
		std::vector<std::string> args = {"--dataset", toy, "--output", dir + "/m.param.nam", "--checkpoint-dir",
		                                 dir + "/ck", "--batch-size", "4", "--crop-len", "4096", "--steps-per-epoch",
		                                 "5", "--seed", "9", "--epochs", "0", "--restart-period", "3",
		                                 "--restart-max-period", "6", "--restart-decay", "0.9", "--stale-epochs", "0"};
		if (!resume.empty()) args.insert(args.end(), {"--resume", resume});
		return parseOptions(args);
	};
	const long N = 8; // crosses the cycle end at epoch 3
	const std::string a = work + "/straight", b = work + "/resumed";
	fs::remove_all(a);
	fs::remove_all(b);
	trainUntil(options(a, ""), N);
	fs::create_directories(b + "/ck");
	writeFileAtomic(b + "/ck/STOP", ""); // stop after epoch 1, mid-cycle
	train(options(b, ""));
	trainUntil(options(b, b + "/ck/latest.ckpt"), N);
	const auto ra = parseCsv(readFile(a + "/ck/metrics.csv")), rb = parseCsv(readFile(b + "/ck/metrics.csv"));
	check((long)ra.size() > N && (long)rb.size() > N, "both runs reached the target epoch", (double)rb.size() - 1, N);
	int bad = 0;
	for (long r = 0; r <= N && r < (long)std::min(ra.size(), rb.size()); r++)
		for (size_t c = 0; c < ra[0].size(); c++)
			if (c != 6) bad += ra[r][c] != rb[r][c]; // column 6 is elapsed_s
	below("metrics.csv cells differing after resume", bad, 0);
	// cycle checkpoint written at the first cycle end, identical state in both runs
	const Checkpoint ca = loadCheckpoint(a + "/ck/cycle_3.ckpt"), cb = loadCheckpoint(b + "/ck/cycle_3.ckpt");
	check(ca.model == cb.model && ca.opt.m == cb.opt.m && ca.opt.v == cb.opt.v && ca.numpyRng == cb.numpyRng &&
	          ca.torchRng == cb.torchRng && ca.bestEsr == cb.bestEsr && ca.bestState == cb.bestState,
	      "epoch-3 checkpoints bit-identical", 0, 0);

	// refusals
	auto refuses = [&](const std::string& what, Options o) {
		bool threw = false;
		try {
			train(o);
		} catch (const std::exception& e) {
			threw = true;
			std::printf("     (%s)\n", e.what());
		}
		check(threw, "refuses " + what, 0, 0);
	};
	Options fixed = options(b, b + "/ck/latest.ckpt");
	fixed.epochs = 20;
	refuses("resuming an open-ended run with fixed --epochs", fixed);
	writeFileAtomic(work + "/bad.ckpt", "not a checkpoint");
	refuses("a file that is not a checkpoint", options(b, work + "/bad.ckpt"));
}

static void testOptions() {
	auto refuses = [](std::vector<std::string> extra) {
		std::vector<std::string> args = {"--dataset", "d", "--output", "o"};
		args.insert(args.end(), extra.begin(), extra.end());
		bool threw = false;
		try {
			parseOptions(args);
		} catch (const std::exception&) {
			threw = true;
		}
		check(threw, "refuses " + extra[0] + (extra.size() > 1 ? " " + extra[1] : ""), 0, 0);
	};
	for (const char* o : {"--knob-boost", "--spectral-norm", "--lora-rank", "--gamma-bound", "--beta-bound",
	                      "--output-limit", "--cond-hidden", "--per-tier-clip", "--skip-nonfinite-grad",
	                      "--rollback-factor", "--rollback-lr-scale", "--rollback-every", "--rollback-patience",
	                      "--rollback-lr-recover", "--max-rollbacks", "--init-from", "--freeze-tiers", "--no-such-option",
	                      "--batch", "--spectral-norm=1"})
		refuses({o});
	refuses({"--widths", "3,8"});
	refuses({"--widths", "8"});
	refuses({"--device", "mps"});
	refuses({"--amp", "bf16"});
	refuses({"--batch-size", "4x"});
	refuses({"--lr"});
	refuses({"--crop-len", "1000"});
	const Options o = parseOptions({"--dataset=d", "-o", "m", "--widths", "8,4", "--device", "cpu", "--amp", "off"});
	check(o.batchSize == 16 && o.cropLen == 44100 && o.epochs == 100 && o.seed == 42, "param_train defaults", 0, 0);
}

static void testRuns() {
	const std::string toy = toyDataset();
	for (const auto& [name, run] : reference().at("runs").members) {
		const std::string dir = work + "/" + name;
		fs::remove_all(dir);
		fs::create_directories(dir);
		Options o = runOptions(run, toy, dir);
		const auto& ref = run.at("metrics").items;
		// the reference run was ended through STOP after 8 epochs at the latest
		const long epochs = (long)ref.size() - 1;
		if (o.epochs == 0) trainUntil(o, epochs);
		else train(o);
		const auto rows = parseCsv(readFile(dir + "/ck/metrics.csv"));
		check((long)rows.size() - 1 >= epochs, name + ": epochs in metrics.csv", (double)rows.size() - 1, (double)epochs);
		bool header = true;
		for (size_t c = 0; c < ref[0].items.size(); c++) header &= rows[0][c] == ref[0].items[c].asString();
		check(header && rows[0].size() == ref[0].items.size(), name + ": metrics.csv header", 0, 0);
		double err[4] = {0, 0, 0, 0};
		int bad = 0;
		for (size_t r = 1; r < std::min<size_t>(rows.size(), ref.size()); r++) {
			for (int c = 1; c <= 4; c++)
				err[c - 1] = std::max(err[c - 1], maxRel(std::stod(rows[r][c]), std::stod(ref[r].items[c].asString())));
			for (size_t c : {size_t(5), size_t(7), size_t(8), size_t(9)}) bad += rows[r][c] != ref[r].items[c].asString();
		}
		const char* col[4] = {"train_loss", "val_loss", "val_esr_w4", "val_esr_w8"};
		for (int c = 0; c < 4; c++) below(name + ": " + col[c] + " max rel difference", err[c], 2e-3);
		below(name + ": lr / cycle / eta_max cells differing", bad, 0);
		for (const char* f : {"/m.param.nam", "/m.best_full.param.nam", "/m.best_lite.param.nam", "/m.optimal.param.nam",
		                      "/ck/latest.ckpt", "/ck/best.ckpt", "/ck/best_lite.ckpt"})
			check(fs::exists(dir + f), name + ": wrote " + (f + 1), 0, 0);
	}
}

int main(int argc, char** argv) {
	if (argc < 5) {
		std::fprintf(stderr, "usage: pnam-tests GROUP FIXTURES TOY_TOOL WORK\n");
		return 2;
	}
	const std::string group = argv[1];
	fixtures = argv[2];
	toyTool = argv[3];
	work = argv[4];
	const std::map<std::string, void (*)()> groups = {
	    {"model", testModel}, {"loss", testLoss},           {"init", testInit},     {"rng", testRng},
	    {"optim", testOptim}, {"schedule", testSchedule},   {"sampling", testSampling},
	    {"export", testExport}, {"runs", testRuns},         {"resume", testResume}, {"options", testOptions}};
	try {
		const auto g = groups.find(group);
		if (g == groups.end()) throw std::runtime_error("unknown group " + group);
		fs::create_directories(work);
		g->second();
	} catch (const std::exception& e) {
		std::printf("FAIL exception: %s\n", e.what());
		return 1;
	}
	std::printf("%d check(s), %d failure(s)\n", checks, failures);
	if (!checks) return 1;
	return failures ? 1 : 0;
}
