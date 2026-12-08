#!/usr/bin/env python3
"""Run the notebook's actual train/export cells on tiny CPU data (PyTorch + NumPy).

This substitutes a small synthetic dataset and CPU for Colab/GPU/data download.
It can also load a trusted real v2 checkpoint passed as the second argument.
This is an execution check, NOT an assessment of training quality or GPU speed.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from trainer_reference import FENS, PIECES, SWAP

ROOT = Path(__file__).resolve().parents[1]


def write_shard(path, count):
    records = np.zeros((count, 36), dtype=np.uint8)
    for i in range(count):
        fen = FENS[i % len(FENS)]
        board = np.zeros(64, dtype=np.uint8)
        for rank, row in enumerate(reversed(fen.split()[0].split('/'))):
            col = 0
            for ch in row:
                if ch.isdigit(): col += int(ch)
                else: board[rank * 8 + col] = PIECES.index(ch); col += 1
        records[i, :32] = board[::2] | (board[1::2] << 4)
        score = (i % 11 - 5) * 50
        records[i, 32:34] = np.frombuffer(struct.pack('<h', score), dtype=np.uint8)
        records[i, 34] = (fen.split()[1] == 'w') | (1 << 1)
    records.tofile(path)


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit('Usage: python3 tests/notebook_training_smoke.py ENGINE [TRUSTED_V2_CHECKPOINT]')
    engine = Path(sys.argv[1]).resolve()
    notebook = json.loads((ROOT / 'fine_tune_nnue512_v3.ipynb').read_text())
    training = ''.join(notebook['cells'][7]['source'])
    export = ''.join(notebook['cells'][9]['source'])
    training = training.replace("assert torch.cuda.is_available(), 'No GPU found: Runtime > Change runtime type > T4 GPU, then run again.'", '')
    training = training.replace("dev = 'cuda'", "dev = 'cpu'")
    training = training.replace('torch.cuda.synchronize(); t_train = time.time()', 't_train = time.time()')
    training = training.replace('torch.cuda.empty_cache()', 'pass')
    training = training.replace('lr=LR, fused=True', 'lr=LR, fused=False')
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        shards = [root / 'shard_000.bin', root / 'shard_001.bin']
        for path in shards: write_shard(path, 64)
        source = Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else root / 'source.pt'
        env = dict(np=np, torch=torch, nn=nn, F=F, os=os, time=time, math=math, struct=struct,
                   SWAP=np.array(SWAP, dtype=np.uint8), FLIP=np.arange(64) ^ 56, HIDDEN=512, BUCKETS=8,
                   QA=255, QB=256, SCALE=400, LAMBDA=.8, BATCH=8, LR=.0001, WARMUP_STEPS=5,
                   LR_END_RATIO=.01, EPOCHS=1, MODE='test', RESUME=True, EV_POV='stm', RES_POV='stm',
                   SOURCE_CHECKPOINT=str(source), WORK_DIR=str(root), REC=36,
                   shard_paths=[str(p) for p in shards], shard_n=[64, 64])
        env['read_records'] = lambda path, start, count: np.fromfile(path, dtype=np.uint8, count=count * 36, offset=start * 36).reshape(-1, 36)
        # Reuse the notebook's record decoding and side-to-move conversion.
        data = ''.join(notebook['cells'][5]['source'])
        exec(data[:data.index("shard_paths = sorted(")], env)
        # A source checkpoint with exactly the original v2 model keys.
        if len(sys.argv) == 2:
            classcode = training[training.index('def onehot768'):training.index('model = Net(')]
            env['SWAP_T'] = torch.tensor(SWAP, dtype=torch.long)
            env['FLIP_T'] = torch.tensor(np.arange(64) ^ 56)
            exec(classcode, env)
            state = env['Net'](512, 8).state_dict(); del state['psqt']
            torch.save({'model': state}, source)
        torch.manual_seed(42)
        exec(training, env)
        assert torch.count_nonzero(env['model'].psqt).item() > 0, 'direct path did not train'
        first = {k: v.detach().clone() for k, v in env['model'].state_dict().items()}
        exec(export, env)
        subprocess.run([str(engine), 'nnuetest', env['net_path'], env['vec_path']], cwd=ROOT, check=True)
        exec(training, env)  # completed checkpoint must resume without changing weights
        assert all(torch.equal(v, env['model'].state_dict()[k]) for k, v in first.items())
        # Tampering with a shard must make resume refuse to proceed.
        with open(shards[0], 'r+b') as f:
            f.seek(-1, os.SEEK_END); f.write(b'\x01')
        try: exec(training, env)
        except AssertionError as e: assert 'does not match' in str(e)
        else: raise AssertionError('resume accepted altered data')
    print('CPU notebook training, export, checkpoint resume and data-change rejection passed; GPU/data download not tested.')


if __name__ == '__main__': main()
