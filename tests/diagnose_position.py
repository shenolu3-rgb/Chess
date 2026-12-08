#!/usr/bin/env python3
"""Compare the reported game's candidate moves with NNUE and classical eval.

Usage: python3 tests/diagnose_position.py ./engine [depth] [network-file]
Each candidate uses a fresh process and a restricted root search. Scores are
selective-search estimates, not an independent chess oracle.
"""
from pathlib import Path
import sys
from uci_regression import Engine, FEN, ROOT

binary = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "engine").resolve()
depth = int(sys.argv[2]) if len(sys.argv) > 2 else 13
net_path = Path(sys.argv[3] if len(sys.argv) > 3 else ROOT / "nnue_512.bin").resolve()
print("network:", net_path)
for use_nnue in (True, False):
    for move in ("b8h8", "f7e7"):
        engine = Engine(binary, ROOT)
        try:
            engine.send("uci")
            engine.until("uciok")
            engine.send("setoption name EvalFile value " + str(net_path))
            load = engine.until("info string")[-1]
            if "loaded from" not in load:
                raise RuntimeError(load)
            engine.send("setoption name UseNNUE value " + str(use_nnue).lower())
            engine.until("info string")
            engine.send("position fen " + FEN)
            engine.send(f"go searchmoves {move} depth {depth}")
            result = engine.until("bestmove")
            info = [line for line in result if line.startswith("info depth ")]
            print(f"{'NNUE' if use_nnue else 'classical':9} {move}: " +
                  (info[-1] if info else "no completed iteration"))
        finally:
            engine.close()
