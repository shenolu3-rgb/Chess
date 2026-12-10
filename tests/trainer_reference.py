#!/usr/bin/env python3
"""Compare the engine against the training notebook's integer inference formula.

This is an independent, dependency-free implementation of cells 5 and 7 in
build_and_train_nnue_512.ipynb. It reads the exported binary, builds the
side-to-move and opponent views, and compares its integer results with the
engine's nnuetest command. No training notebook code or downloads are executed.
"""
import array
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    # Game position and the line 40...Rbh8 41.d8=Q Rh2+ 42.Kf1 Rxd8 43.Rxd8.
    "1r6/1p1P1k1r/2pR2p1/2R1p3/P3PpP1/5P2/P5K1/8 b - - 0 40",
    "7r/1p1P1k1r/2pR2p1/2R1p3/P3PpP1/5P2/P5K1/8 w - - 1 41",
    "3Q3r/1p3k1r/2pR2p1/2R1p3/P3PpP1/5P2/P5K1/8 b - - 0 41",
    "3Q3r/1p3k2/2pR2p1/2R1p3/P3PpP1/5P2/P5Kr/8 w - - 1 42",
    "3Q3r/1p3k2/2pR2p1/2R1p3/P3PpP1/5P2/P6r/5K2 b - - 2 42",
    "3r4/1p3k2/2pR2p1/2R1p3/P3PpP1/5P2/P6r/5K2 w - - 0 43",
    "3R4/1p3k2/2p3p1/2R1p3/P3PpP1/5P2/P6r/5K2 b - - 0 43",
]
SWAP = (0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6)
PIECES = " PNBRQKpnbrqk"


def read_array(stream, kind, count):
    values = array.array(kind)
    values.frombytes(stream.read(count * values.itemsize))
    if len(values) != count:
        raise ValueError("truncated NNUE file")
    if sys.byteorder != "little":
        values.byteswap()
    return values


def load(path):
    with path.open("rb") as f:
        magic, ver, inputs, hidden, qa, qb, scale, buckets = struct.unpack("<4s7I", f.read(32))
        if magic != b"NNUE" or ver not in (2, 3) or (inputs, hidden, qa, qb, scale) != (768, 512, 255, 256, 400) or buckets not in (1, 8):
            raise ValueError("unsupported NNUE header")
        ft_w = read_array(f, "h", inputs * hidden)
        ft_b = read_array(f, "h", hidden)
        out_w = read_array(f, "h", buckets * 2 * hidden)
        out_b = read_array(f, "i", buckets)
        psqt = read_array(f, "i", inputs) if ver == 3 else [0] * inputs
        if f.read(1):
            raise ValueError("trailing bytes in NNUE file")
    return hidden, qa, qb, scale, buckets, ft_w, ft_b, out_w, out_b, psqt


def eval_reference(fen, net):
    hidden, qa, qb, scale, buckets, ft_w, ft_b, out_w, out_b, psqt = net
    fields = fen.split()
    board = [0] * 64
    for rank, row in enumerate(reversed(fields[0].split("/"))):
        file = 0
        for char in row:
            if char.isdigit():
                file += int(char)
            else:
                board[rank * 8 + file] = PIECES.index(char)
                file += 1
    # Exactly the notebook's to_stm_view / both_views: flip vertically and swap colours.
    flip_swap = lambda view: [SWAP[view[sq ^ 56]] for sq in range(64)]
    stm = board if fields[1] == "w" else flip_swap(board)
    other = flip_swap(stm)
    bucket = 0 if buckets == 1 else min(7, max(0, (sum(piece != 0 for piece in stm) - 2) // 4))
    total = int(out_b[bucket])
    linear = 0
    for perspective, view in enumerate((stm, other)):
        acc = list(ft_b)
        for sq, piece in enumerate(view):
            if piece:
                feature = (piece - 1) * 64 + sq
                linear += (1 if perspective == 0 else -1) * psqt[feature]
                offset = feature * hidden
                for j in range(hidden):
                    acc[j] += ft_w[offset + j]
        for j, value in enumerate(acc):
            value = min(qa, max(0, value))
            total += value * value * out_w[bucket * 2 * hidden + perspective * hidden + j]
    # Python // rounds negatives down; the notebook and C++ truncate toward zero.
    numerator = total * scale
    return ((1 if numerator >= 0 else -1) * (abs(numerator) // (qa * qa * qb))
            + (1 if linear >= 0 else -1) * (abs(linear) // 512))


def main():
    engine = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "engine").resolve()
    net_path = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "nnue_512.bin").resolve()
    net = load(net_path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as vectors:
        for fen in FENS:
            vectors.write(f"{fen}\t{eval_reference(fen, net)}\n")
        vectors.flush()
        subprocess.run([str(engine), "nnuetest", str(net_path), vectors.name], cwd=ROOT, check=True)
    print("Notebook-formula score after 43.Rxd8 (Black to move):", eval_reference(FENS[-1], net), "cp")


if __name__ == "__main__":
    main()
