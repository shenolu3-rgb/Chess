#!/usr/bin/env python3
"""Regression checks for Renegade 1.3.1's net and the evaluator adapter.

Usage: python3 tests/renegade_regression.py /path/to/engine [network-file]
Reference vectors were obtained from Renegade v1.3.1's `eval` command with
halfmove clock zero, converting internal units using trunc(units * 100 / 370).
The conversion is our fixed experimental search calibration, not Renegade's
move-number-dependent UCI reporting scale. Positions include both sides,
castling, promotions, en passant, middlegames and endgames.
"""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

from uci_regression import Engine, ROOT

EXPECTED_SHA256 = "87cefa667e1cc99f181a8f7987e97de48c697fb51d13a9b80883275c38ec0a5c"


def run(binary, *args, timeout=180):
    result = subprocess.run([str(binary), *map(str, args)], cwd=ROOT, text=True,
                            capture_output=True, timeout=timeout, check=True)
    if "RESULT: PASS" not in result.stdout:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    binary = Path(sys.argv[1]).resolve()
    net = Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else ROOT / "renegade-net-36.bin"
    digest = hashlib.sha256(net.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise AssertionError(f"unexpected network SHA-256: {digest}")
    output = run(binary, "nnuetest", net, ROOT / "tests/renegade_reference_vectors.txt")
    if "Positions: 155   exact matches: 155   max |diff|: 0" not in output:
        raise AssertionError(output)
    print("PASS: 155/155 independent Renegade reference vectors")
    run(binary, "nnuecheck", net, "2")
    print("PASS: incremental make/unmake, castling, promotion, en passant and null moves")
    run(binary, "nnuelazy", net)
    print("PASS: randomized lazy make/unmake and null moves")

    # Switching, failed reload and re-enabling must not crash or lose the net.
    e = Engine(binary, ROOT)
    try:
        e.send("uci")
        e.until("uciok")
        for path in (ROOT / "nnue_512.bin", net):
            e.send("setoption name EvalFile value " + str(path))
            assert "loaded from" in e.until("info string")[-1]
            e.send("position startpos")
            e.send("go depth 2")
            assert e.until("bestmove")[-1] != "bestmove 0000"
        with tempfile.NamedTemporaryFile() as bad:
            bad.write(b"not a network")
            bad.flush()
            e.send("setoption name EvalFile value " + bad.name)
            assert "load failed" in e.until("info string")[-1]
        e.send("setoption name UseNNUE value false")
        assert "inactive" in e.until("info string")[-1]
        e.send("setoption name UseNNUE value true")
        assert "active" in e.until("info string")[-1]
        e.send("position startpos")
        e.send("go depth 2")
        assert e.until("bestmove")[-1] != "bestmove 0000"
    finally:
        e.close()
    print("PASS: UCI network switching and failed reload")


if __name__ == "__main__":
    main()
