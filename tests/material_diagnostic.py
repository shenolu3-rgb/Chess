#!/usr/bin/env python3
"""Compare NNUE static and fixed-depth search scores on material probes.

These are diagnostic positions, not an Elo test or ground-truth piece values.
Each search starts with a cleared hash. Only the supplied neural net is used.
"""
import argparse
from pathlib import Path

from trainer_reference import eval_reference, load
from uci_regression import Engine

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ('start', 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'),
    ('white missing a1 rook', 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w Kkq - 0 1'),
    ('black missing a8 rook', '1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQk - 0 1'),
    ('white missing queen', 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1'),
    ('black missing queen', 'rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'),
    ('white missing b1 knight', 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/R1BQKBNR w KQkq - 0 1'),
    ('black to move, no a8 rook', '1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQk - 0 1'),
    ('after 43.Rxd8', '3R4/1p3k2/2p3p1/2R1p3/P3PpP1/5P2/P6r/5K2 b - - 0 43'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', type=lambda p: Path(p).resolve())
    parser.add_argument('network', type=lambda p: Path(p).resolve())
    parser.add_argument('--depth', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.depth <= 20: parser.error('depth must be between 1 and 20')
    net = load(args.network)
    engine = Engine(args.engine, ROOT)
    try:
        engine.send('uci'); engine.until('uciok')
        engine.send('setoption name UseNNUE value true'); engine.until('info string')
        engine.send('setoption name EvalFile value ' + str(args.network))
        reply = engine.until('info string')[-1]
        if 'loaded from' not in reply: raise RuntimeError(reply)
        print('Network:', args.network, '| fixed search depth:', args.depth)
        print(f'{"Position":32} {"static cp":>10} {"search score":>15}  best move')
        for name, fen in CASES:
            engine.send('ucinewgame'); engine.send('isready'); engine.until('readyok')
            engine.send('position fen ' + fen); engine.send('go depth ' + str(args.depth))
            lines = engine.until('bestmove')
            infos = [x for x in lines if x.startswith(f'info depth {args.depth} ') and ' score ' in x]
            if not infos: raise RuntimeError('No completed search score: ' + repr(lines))
            words = infos[-1].split(); idx = words.index('score')
            score = ' '.join(words[idx+1:idx+3])
            print(f'{name:32} {eval_reference(fen, net):10} {score:>15}  {lines[-1].split()[1]}')
    finally:
        engine.close()


if __name__ == '__main__': main()
