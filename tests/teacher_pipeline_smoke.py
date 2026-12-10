#!/usr/bin/env python3
"""Run notebook teacher pipeline on a tiny dataset using a local UCI engine.

Requires python-chess. For a meaningful end-to-end test supply a trusted
Stockfish executable; data is tiny and NOT suitable for NNUE training.
"""
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
import chess
import chess.engine

ROOT = Path(__file__).resolve().parents[1]


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: python3 tests/teacher_pipeline_smoke.py /path/to/stockfish')
    notebook = json.loads((ROOT / 'fine_tune_nnue512_v3.ipynb').read_text())
    code = next(''.join(c['source']) for c in notebook['cells']
                if ''.join(c['source']).startswith('# ===== 6a. Prepare Stockfish'))
    # Test the definitions, then supply small local settings explicitly.
    code = code[:code.index('benchmark_teacher()\nif TEACHER_BENCHMARK_ONLY:')]
    with tempfile.TemporaryDirectory() as d:
        env = dict(os=os, sys=sys, subprocess=subprocess, shutil=shutil, json=json, time=time, hashlib=hashlib,
                   random=random, tarfile=tarfile, urllib=urllib, chess=chess, STOCKFISH_PATH=str(Path(sys.argv[1]).resolve()),
                   TMP_DIR=d, WORK_DIR=d, MODE='test', TEACHER_SEED=42, TEACHER_TRAIN_GAMES=3,
                   TEACHER_VAL_GAMES=2, TEACHER_TEST_GAMES=2, TEACHER_PLAY_NODES=500, TEACHER_LABEL_NODES=3000,
                   TEACHER_MAX_PLIES=80, TEACHER_STRIDE=3, TEACHER_PER_GAME=10, TEACHER_OPENING_RANDOM_PLIES=8,
                   TEACHER_INCLUDE_REPORTED_POSITION=True, TEACHER_REPORTED_NODES=200000, TEACHER_REPORTED_PV_PLIES=6,
                   MAX_EVAL=2000)
        exec(code, env)
        env['benchmark_teacher']()
        path, groups = env['run_teacher_pipeline']()
        keys, ids = set(), {}
        for group, rows in groups.items():
            assert rows
            ids[group] = {r['game_id'] for r in rows}
            for row in rows:
                b = chess.Board(row['fen']); key = env['teacher_position_key'](b)
                assert b.is_valid() and not b.is_check() and key not in keys
                assert isinstance(row['cp_stm'], int) and abs(row['cp_stm']) <= 2000
                keys.add(key)
        assert not (ids['train'] & ids['validation'] or ids['train'] & ids['test'] or ids['validation'] & ids['test'])
        # Interrupted writes must be truncated, completed games must not be generated again.
        with open(path, 'ab') as f: f.write(b'{"partial":')
        _, resumed = env['run_teacher_pipeline']()
        assert resumed == groups
        env['TEACHER_LABEL_NODES'] += 1
        try: env['run_teacher_pipeline']()
        except AssertionError as e: assert 'settings or Stockfish changed' in str(e)
        else: raise AssertionError('changed teacher settings were accepted')
    print('Teacher pipeline passed: legal scores, game/input disjointness, partial recovery, resume and config rejection.')


if __name__ == '__main__': main()
