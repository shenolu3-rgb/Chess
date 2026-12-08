#!/usr/bin/env python3
"""Exercise v2/v3 network loading and v3 incremental updates with synthetic weights.

The synthetic network is derived from the real v2 binary but is NOT trained or
suitable for play. No external Python packages are required.
"""
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from trainer_reference import FENS, eval_reference, load

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=True).stdout


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: python3 tests/v3_regression.py /path/to/engine')
    engine = str(Path(sys.argv[1]).resolve())
    old = (ROOT / 'nnue_512.bin').read_bytes()
    assert struct.unpack_from('<I', old, 4)[0] == 2
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        v3head = bytearray(old)
        struct.pack_into('<I', v3head, 4, 3)
        zero = td / 'zero.bin'
        zero.write_bytes(v3head + bytes(4 * 768))
        rng = random.Random(42)
        weights = [rng.randrange(-300000, 300001) for _ in range(768)]
        synthetic = td / 'synthetic.bin'
        synthetic.write_bytes(v3head + struct.pack('<768i', *weights))
        oldnet, zeronet, newnet = load(ROOT / 'nnue_512.bin'), load(zero), load(synthetic)
        assert all(eval_reference(f, oldnet) == eval_reference(f, zeronet) for f in FENS)
        assert any(eval_reference(f, oldnet) != eval_reference(f, newnet) for f in FENS)
        for net in (zero, synthetic):
            run(sys.executable, str(ROOT / 'tests/trainer_reference.py'), engine, str(net))
        for mode in ('nnuecheck', 'nnuelazy'):
            out = run(engine, mode, str(synthetic))
            assert 'RESULT: PASS' in out, out
        # V3 files must be exact length; failed loads must report failure.
        for malformed in (synthetic.read_bytes()[:-1], synthetic.read_bytes() + b'!'):
            bad = td / 'bad.bin'
            bad.write_bytes(malformed)
            result = subprocess.run([engine, 'nnuetest', str(bad), str(td / 'nonexistent')],
                                    cwd=ROOT, capture_output=True, text=True)
            assert result.returncode != 0 and 'wrong file size' in result.stdout + result.stderr
        print('v3 tests passed: zero-path compatibility, independent inference, lazy/eager updates, malformed files')


if __name__ == '__main__':
    main()
