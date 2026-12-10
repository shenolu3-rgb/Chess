#!/usr/bin/env python3
"""Test the actual notebook Zstandard helper; requires Python zstandard."""
import json
import os
import shutil
import tempfile
from pathlib import Path

import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]


def main():
    notebook = json.loads((ROOT / 'fine_tune_nnue512_v3.ipynb').read_text())
    code = next(''.join(c['source']) for c in notebook['cells']
                if ''.join(c['source']).startswith('# ===== 2. Tools:'))
    helper = code[code.index('def unpack_zstd_prefix('):code.index("if not os.path.exists(os.path.expanduser('~/.cargo/bin/cargo')):")]
    env = {'os': os, 'shutil': shutil, 'zstd': zstd}
    exec(helper, env)
    decompress = env['unpack_zstd_prefix']
    with tempfile.TemporaryDirectory() as d:
        source, output = Path(d) / 'file.zst', Path(d) / 'output'
        data1, data2 = os.urandom(800000), os.urandom(700000)
        compressor = zstd.ZstdCompressor(write_checksum=True)
        frame1, frame2 = compressor.compress(data1), compressor.compress(data2)
        source.write_bytes(frame1 + frame2)
        decompress(source, output)
        assert output.read_bytes() == data1 + data2
        # A ranged download may stop inside its last frame: preserve its valid prefix.
        source.write_bytes(frame1 + frame2[:len(frame2)//2])
        decompress(source, output)
        result = output.read_bytes()
        assert len(result) > len(data1) and (data1 + data2).startswith(result)
        # A malformed header and a damaged checksum must not be treated as a prefix.
        for bad in (b'not a zstd file', frame1[:-1] + bytes([frame1[-1] ^ 1])):
            source.write_bytes(bad)
            try: decompress(source, output)
            except (zstd.ZstdError, RuntimeError): pass
            else: raise AssertionError('accepted malformed Zstandard data')
        source.write_bytes(b'')
        try: decompress(source, output)
        except RuntimeError: pass
        else: raise AssertionError('accepted an empty Zstandard prefix')
    print('Notebook Zstandard helper passed: concatenated frames, truncated prefix, corruption, empty input.')


if __name__ == '__main__': main()
