#!/usr/bin/env python3
"""Developer tool: load an exported .param.nam with parametric-nam's own loader and compare with pnam-render.

  python tools/check_export.py --pn <parametric-nam checkout> --nam m.param.nam --input in.wav --w4 a.wav --w8 b.wav
where a.wav / b.wav are `pnam-render m.param.nam in.wav a.wav --tier 4|8` (default knobs).
"""
import argparse, sys

sys.dont_write_bytecode = True
import numpy as np
import soundfile as sf
import torch

ap = argparse.ArgumentParser()
for a in ('pn', 'nam', 'input', 'w4', 'w8'):
    ap.add_argument('--' + a, required=True)
a = ap.parse_args()
sys.path.insert(0, a.pn)
import nam_infer

x, _ = sf.read(a.input, dtype='float32')
worst = 0.0
for quality, width, path in (('lite', 4, a.w4), ('full', 8, a.w8)):
    model, defs = nam_infer.load_model(a.nam, torch.device('cpu'), quality=quality)
    assert model.channels == width
    knobs = torch.tensor([[nam_infer._knob_default(d) for d in defs]])
    with torch.no_grad():
        ref = model(torch.from_numpy(x)[None, None], knobs)[0, 0].numpy()
    ours, _ = sf.read(path, dtype='float32')
    err = float(np.linalg.norm(ours - ref) / np.linalg.norm(ref))
    worst = max(worst, err)
    print(f'w{width}: relative L2 difference {err:.2e} over {len(ref)} samples')
sys.exit(0 if worst < 1e-5 else 1)
