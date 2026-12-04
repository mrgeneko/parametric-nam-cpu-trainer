# parametric-nam-cpu-trainer

A standalone C++ command-line trainer for the parametric NAM model (A2 + FiLM knob conditioning) that
parametric-nam's `param_train.py` trains with PyTorch. It runs on the CPU and needs neither Python nor PyTorch.

It reads the same dataset folder (`sweep.wav`, `outputs.npy`, `params.csv`, `config.json`) and writes the same
`.param.nam` files (both widths, 4 and 8, in one SlimmableContainer) and the same `metrics.csv`.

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
`best.ckpt`, `best_lite.ckpt`, `cycle_<epoch>.ckpt`. Resume with the same options plus `--resume ck/latest.ckpt`.

`build/pnam-render model.param.nam in.wav out.wav [--tier 4|8] [--params 0.5,0.7]` runs an exported file.

Quick end-to-end check on a tiny synthetic dataset (a few seconds):

    ctest --test-dir build -R end_to_end --output-on-failure

`tools/check_export.py` (developer tool) loads an exported file with parametric-nam's own loader and compares its
output with `pnam-render`.

Memory: each thread holds working buffers for both widths; a run with 10 threads, batch 64 and
`--crop-len 48000` peaked at about 2.4 GB.

## How it is checked

`tests/fixtures` holds values computed by PyTorch from param_train.py; `tools/make_reference.py` regenerates them
(developer tool, needs Python, PyTorch and a parametric-nam checkout). Test groups: model output, loss and gradients
(against float64 PyTorch), initial weights, random streams and train/val split, clipping + AdamW, learning-rate
schedules, the crops drawn in whole param_train runs, the exported fields, `metrics.csv` of whole runs, resume
(bit-identical), option refusal, end to end.

With the same seed and options, this trainer starts from the same weights and draws the same crops and validation
windows as `param_train.py --device cpu`. In one 15-step run on a real dataset (batch 64, crop 48000) the
`metrics.csv` losses and ESRs agreed with param_train to within about 0.1 %. Training is chaotic, so loss curves track closely at first and drift apart
over many steps; equal final quality can only be judged from full runs.

## Not implemented

Passing any of these options is an error:

- `--spectral-norm`
- `--lora-rank`
- `--cond-hidden` (knob encoder)
- `--gamma-bound`, `--beta-bound` (FiLM bounds)
- `--output-limit`
- `--knob-boost`
- `--per-tier-clip`
- `--skip-nonfinite-grad`
- `--rollback-factor`, `--rollback-lr-scale`, `--rollback-every`, `--rollback-patience`, `--rollback-lr-recover`,
  `--max-rollbacks`
- `--init-from`, `--freeze-tiers`
- `--widths` other than `4,8` (including single-width and extra middle tiers)
- `--device` other than `cpu`/`auto`; `--amp` other than `off`

Also missing (no option involved):

- the end-of-run **parameter sensitivity** and **per-combination ESR** reports, which param_train runs by default
  (`--skip-param-sensitivity` and `--skip-per-combo-esr` are accepted and change nothing);
- the end-of-run export round-trip printout and the GPU hang watchdog;
- datasets without knobs; `outputs.npy` types other than float32; WAV encodings other than PCM 16/24/32 and float.

Only schema_version 1 files are written (and read by `pnam-render`).

## Differences from param_train.py

- Checkpoints are this program's own format. It cannot read `.pt` files, and PyTorch cannot read `.ckpt` files.
- Resume continues exactly: the random-generator and schedule state are saved. param_train reseeds on resume.
- A fixed-`--epochs` run can only be resumed with the same `--epochs`, and a resume cannot switch between
  fixed and open-ended.
- `--device auto` means CPU here (param_train refuses to fall back to the CPU).
- The duplicate-output warning checks up to 20 evenly spaced rows, not a random 20.
- `.input_level_file` input levels are read with a simple tag scan, not an XML parser.
- Exported JSON has the same fields and values, but numbers may be formatted differently.
- Console messages are shorter.

## Licence

MIT, see LICENSE. Third-party code: see THIRD_PARTY_NOTICES.md.
