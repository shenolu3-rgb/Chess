#!/usr/bin/env python3
"""Execute the notebook's NumPy export/formula with a synthetic model (needs NumPy).

This does not run GPU training. It checks the actual notebook export against the
independent reference and engine, including nonzero linear weights.
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from trainer_reference import FENS, PIECES, SWAP, eval_reference, load

ROOT = Path(__file__).resolve().parents[1]

class Tensor:
    def __init__(self, value): self.value = np.asarray(value)
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value


def stm_boards():
    views = []
    for fen in FENS:
        board = np.zeros(64, dtype=np.uint8)
        placement, turn, *_ = fen.split()
        for rank, row in enumerate(reversed(placement.split('/'))):
            col = 0
            for ch in row:
                if ch.isdigit(): col += int(ch)
                else:
                    board[rank * 8 + col] = PIECES.index(ch)
                    col += 1
        if turn == 'b': board = np.array(SWAP, dtype=np.uint8)[board[np.arange(64) ^ 56]]
        views.append(board)
    return np.array(views)


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: python3 tests/notebook_v3_smoke.py /path/to/engine')
    engine = str(Path(sys.argv[1]).resolve())
    n = json.loads((ROOT / 'fine_tune_nnue512_v3.ipynb').read_text())
    cells = [''.join(c['source']) for c in n['cells'] if c['cell_type'] == 'code']
    for code in cells: compile(code, '<notebook>', 'exec')
    code = next(c for c in cells if c.startswith('# ===== 7. Quantise'))
    net = load(ROOT / 'nnue_512.bin')
    hidden, qa, qb, scale, buckets, fw, fb, ow, ob, _ = net
    rng = random.Random(42)
    psqt = np.array([rng.uniform(-1.5, 1.5) for _ in range(768)], dtype=np.float32)
    model = SimpleNamespace(
        ft=SimpleNamespace(weight=Tensor(np.asarray(fw, np.float32).reshape(768, hidden).T / qa),
                           bias=Tensor(np.asarray(fb, np.float32) / qa)),
        out_w=Tensor(np.asarray(ow, np.float32).reshape(buckets, 2 * hidden) / qb),
        out_b=Tensor(np.asarray(ob, np.float64) / (qa * qa * qb)), psqt=Tensor(psqt))
    with tempfile.TemporaryDirectory() as td:
        env = dict(model=model, np=np, QA=qa, QB=qb, SCALE=scale, BUCKETS=buckets, HIDDEN=hidden,
                   SWAP=np.array(SWAP, np.uint8), FLIP=np.arange(64) ^ 56,
                   MODE='test', WORK_DIR=td, os=__import__('os'), struct=__import__('struct'))
        exec(code[:code.index('sample = VAL_B')], env)
        boards = stm_boards()
        scores = env['int_cp'](boards)
        assert np.max(np.abs(env['float_cp'](boards) - scores)) < 2.1
        start = code.index("net_name = f'nnue_")
        end = code.index('# test vectors for the engine')
        exec(code[start:end], env)
        candidate = Path(env['net_path'])
        reference = load(candidate)
        assert [int(x) for x in scores] == [eval_reference(f, reference) for f in FENS]
        subprocess.run([sys.executable, str(ROOT / 'tests/trainer_reference.py'), engine, str(candidate)],
                       cwd=ROOT, capture_output=True, text=True, check=True)
    print('Notebook NumPy export and engine inference agree; GPU training not exercised.')


if __name__ == '__main__': main()
