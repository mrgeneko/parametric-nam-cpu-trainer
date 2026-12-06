# parametric-nam-cpu-trainer

A standalone C++ command-line trainer for the parametric NAM model (A2 + FiLM knob conditioning) that
parametric-nam's `param_train.py` trains with PyTorch. It runs on the CPU and needs neither Python nor PyTorch.

It reads the same dataset folder (`sweep.wav`, `outputs.npy`, `params.csv`, `config.json`) and writes the same
`.param.nam` files (every width of `--widths`, default 4 and 8, in one SlimmableContainer), the same `metrics.csv`
and the same end-of-run reports.

Status: early. See "Not implemented" and "Differences" below.

## Build

CMake 3.20+ and a C++20 compiler with GCC vector extensions (GCC 12+, Clang, Apple Clang).

    cmake -S . -B build
    cmake --build build -j
    ctest --test-dir build --output-on-failure

SIMD is selected **at build time**, not at run time:

| Option | Effect |
|---|---|
| `-DPNAM_NATIVE=ON` (default) | `-march=native` (x86-64) / `-mcpu=native` (arm64). The binary may not run on other CPUs. |
| `-DPNAM_NATIVE=OFF` | x86-64: `-mavx2 -mfma` (AVX2 and FMA are required); arm64: baseline NEON. |
| `-DPNAM_AVX512=ON` | x86-64: 16-wide AVX-512 kernels. Not yet tested. |

Platforms: macOS arm64 (NEON) and Linux x86-64 (AVX2, GCC 15, both `PNAM_NATIVE` settings) are tested. Windows has
**not** been built yet. On Windows use MinGW GCC or the clang++ driver; MSVC is rejected (no vector extensions).
Little-endian hosts only.

## Use

    build/pnam-train --dataset path/to/dataset --output model.param.nam --checkpoint-dir ck \
        --epochs 0 --batch-size 64 --crop-len 48000

Options have param_train.py's names and defaults (`--help` lists them). `--threads N` (default: all logical CPUs) is
the one addition; the result does not depend on it. The best count depends on the machine, especially one with
efficiency cores, so try a few. The epoch line on the console ends with the training time per step. Stop an open-ended run with
`touch ck/STOP`, Ctrl-C or SIGTERM; it finishes the epoch.

Written during training: `model.best_full.param.nam`, `model.best_lite.param.nam`, `model.optimal.param.nam`; at the
end `model.param.nam` (each width's best-epoch weights). In the checkpoint directory: `metrics.csv`, `latest.ckpt`,
`best.ckpt`, `best_lite.ckpt`, `cycle_<epoch>.ckpt`. With more than two widths there are also `best_w<N>` files for the
middle ones. Resume with the same options plus `--resume ck/latest.ckpt`.

After training it prints, as param_train does, the parameter sensitivity of every width, the per-combination ESR
(summary on the console, `per_combo_esr_w<N>.csv` in the checkpoint directory) and an export round-trip check.
`--skip-param-sensitivity` and `--skip-per-combo-esr` turn the first two off.

`build/pnam-render model.param.nam in.wav out.wav [--tier N] [--params 0.5,0.7]` runs an exported file; `N` is the
channel width.

### Optional features

As in param_train.py: `--widths` (any list of widths from 1 to 32), `--cond-hidden`, `--spectral-norm`,
`--gamma-bound`, `--beta-bound`, `--act-bound` (soft bounds, below),
`--knob-boost`, `--per-tier-clip`, `--skip-nonfinite-grad`, the `--rollback-*` options with `--max-rollbacks`,
`--init-from` (a `.ckpt` of this program) and `--freeze-tiers`.

- Widths of 4, 8, 16 and 32 have kernels of their own width. Any other width runs in the next larger one with the
  extra channels held at zero, so it costs about as much as that width. 4 and 8 are unaffected.
- `--cond-hidden` files are parametric `schema_version` 3 (`film+cond`). parametric-nam's Python loaders read them;
  the C++ players of the NeuralAmpModelerCore fork accept schema_version 1 only and refuse such a file.
- Other widths and `--spectral-norm` runs write ordinary schema_version 1 files.
- The divergence guard's snapshot and counters are not stored in checkpoints (nor are they in param_train).

Quick end-to-end check on a tiny synthetic dataset (a few seconds):

    ctest --test-dir build -R end_to_end --output-on-failure

`tools/check_export.py` (developer tool) loads an exported 4/8 file with parametric-nam's own loader and compares
its output with `pnam-render`.

Memory: each thread holds working buffers for every width; a run with 10 threads, batch 64 and
`--crop-len 48000` peaked at about 2.4 GB.

## How it is checked

`tests/fixtures` holds values computed by PyTorch from param_train.py; `tools/make_reference.py` regenerates them
(developer tool, needs Python, PyTorch and a parametric-nam checkout). Test groups: model output, loss and gradients
(against float64 PyTorch), initial weights, other widths, the knob encoder and spectral norm (init, output,
gradients, exported fields), the end-of-run reports, random streams and train/val split, clipping + AdamW,
learning-rate schedules, the crops drawn in whole param_train runs, the exported fields, `metrics.csv` of whole runs
(with and without the optional features, including the guard's messages), resume (bit-identical), option refusal,
end to end.

With the same seed and options, this trainer starts from the same weights and draws the same crops and validation
windows as `param_train.py --device cpu`. In one 15-step run on a real dataset (batch 64, crop 48000) the
`metrics.csv` losses and ESRs agreed with param_train to within about 0.1 %. Training is chaotic, so loss curves track closely at first and drift apart
over many steps; equal final quality can only be judged from full runs.

## Soft bounds (export schema 4)

`--gamma-bound G`, `--beta-bound B` and `--act-bound S` bound the FiLM scale and shift and the pre-activation, with
the formulas of param_train.py: `gamma = 1 + G*tanh((raw-1)/G)` (G < 0 is its positive-only sigmoid form),
`beta = B*tanh(raw/B)`, and `h = S*tanh(h/S)` after FiLM, before the LeakyReLU. 0 turns each off. Any bound makes the
export schema 4 (`type` gets `+bound`; `film_bound` and `activation_bound` are written as param_train does), and a
checkpoint records them: `--resume` with different bounds is refused, `--init-from` allows them.

The bounds are checked against PyTorch (output, loss and gradients, both kernel layouts) and the files against the
NeuralAmpModelerCore schema 4 reader. The activation bound runs the scalar tanh path and costs about 7% per step at
width 4; the FiLM bounds cost nothing measurable.

## Not implemented

Passing any of these options is an error:

- `--lora-rank`
- `--output-limit` (and `--overshoot-weight`, which only acts on the limiter's pre-limit output)
- `--device` other than `cpu`/`auto`; `--amp` other than `off`
- widths above 32

Also missing (no option involved):

- the GPU hang watchdog;
- datasets without knobs; `outputs.npy` types other than float32; WAV encodings other than PCM 16/24/32 and float.

## Differences from param_train.py

- Checkpoints are this program's own format. It cannot read `.pt` files, and PyTorch cannot read `.ckpt` files.
- Resume continues exactly: the random-generator and schedule state are saved. param_train reseeds on resume.
- A fixed-`--epochs` run can only be resumed with the same `--epochs`, and a resume cannot switch between
  fixed and open-ended.
- `--resume` of a spectral-norm run needs `--spectral-norm`, and the reverse is refused too.
- `--device auto` means CPU here (param_train refuses to fall back to the CPU).
- The duplicate-output warning checks up to 20 evenly spaced rows, not a random 20.
- `.input_level_file` input levels are read with a simple tag scan, not an XML parser.
- Exported JSON has the same fields and values, but numbers may be formatted differently.
- Console messages are shorter.

## Licence

MIT, see LICENSE. Third-party code: see THIRD_PARTY_NOTICES.md.

Thanks to Mike Oliphant's [cpugrad](https://github.com/mikeoliphant/cpugrad) (MIT), whose approach to CPU training of NAM models inspired this trainer and whose bundled PFFFT copy is used here.
