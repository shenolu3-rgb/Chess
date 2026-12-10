#!/usr/bin/env python3
"""UCI integration tests. Requires Python 3 and a C++17 compiler, no Python packages."""
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
FEN = "1r6/1p1P1k1r/2pR2p1/2R1p3/P3PpP1/5P2/P5K1/8 b - - 0 40"


class Engine:
    def __init__(self, binary, cwd):
        self.p = subprocess.Popen([str(binary), "uci"], cwd=cwd, text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, bufsize=1)
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def send(self, command):
        self.p.stdin.write(command + "\n")
        self.p.stdin.flush()

    def until(self, prefix):
        lines = []
        while True:
            line = self.lines.get(timeout=30)
            if line is None:
                raise AssertionError("engine exited before " + prefix)
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def close(self):
        if self.p.poll() is None:
            self.send("quit")
            self.p.wait(timeout=5)
        self.p.stdin.close()
        self.p.stdout.close()


class UCITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary = Path(cls.tmp.name) / "engine"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-pthread",
                        str(ROOT / "chess_engine_nnue512.cpp"), "-o", str(cls.binary)], check=True)
        shutil.copyfile(ROOT / "nnue_512.bin", Path(cls.tmp.name) / "nnue_512.bin")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        # Deliberately launch from elsewhere: default net must be found beside the executable.
        self.engine = Engine(self.binary, "/")
        self.engine.send("uci")
        hello = self.engine.until("uciok")
        self.assertTrue(any("NNUE active:" in x and self.tmp.name in x for x in hello), hello)

    def tearDown(self):
        self.engine.close()

    def search(self, position, go):
        self.engine.send(position)
        self.engine.send(go)
        return self.engine.until("bestmove")

    def test_hash_option_resizes_and_validates(self):
        # The advertised option and active table size should agree; setting it
        # clears old entries before searching with the resized table.
        self.engine.send("uci")
        hello = self.engine.until("uciok")
        self.assertTrue(any(x == "option name Hash type spin default 96 min 1 max 1024" for x in hello), hello)
        self.engine.send("setoption name Hash value 1")
        self.assertIn("Hash set to 1 MiB", self.engine.until("info string")[-1])
        self.engine.send("uci")
        hello = self.engine.until("uciok")
        self.assertTrue(any(x == "option name Hash type spin default 96 min 1 max 1024" for x in hello), hello)
        self.engine.send("setoption name Hash value 0")
        self.assertIn("invalid Hash value", self.engine.until("info string")[-1])
        self.engine.send("setoption name Hash value 1025")
        self.assertIn("invalid Hash value", self.engine.until("info string")[-1])
        lines = self.search("position startpos", "go depth 3")
        self.assertTrue(any(x.startswith("info depth 3 ") for x in lines), lines)
        self.assertNotEqual(lines[-1], "bestmove 0000")

    def test_depth_and_searchmoves(self):
        lines = self.search("position startpos", "go searchmoves e2e4 depth 3")
        self.assertEqual(lines[-1], "bestmove e2e4")
        self.assertTrue(any(x.startswith("info depth 3 ") for x in lines), lines)
        self.assertFalse(any(x.startswith("info depth 4 ") for x in lines), lines)
        lines = self.search("position startpos", "go depth 1")
        self.assertTrue(any(x.startswith("info depth 1 ") for x in lines), lines)
        self.assertFalse(any(x.startswith("info depth 2 ") for x in lines), lines)

    def test_nodes_and_early_stop(self):
        lines = self.search("position startpos", "go nodes 1")
        self.assertNotEqual(lines[-1], "bestmove 0000")
        self.engine.send("position startpos")
        self.engine.send("go infinite")
        self.engine.send("stop")
        lines = self.engine.until("bestmove")
        self.assertNotEqual(lines[-1], "bestmove 0000")
        lines = self.search("position startpos", "go depth 1")
        self.assertNotEqual(lines[-1], "bestmove 0000")

    def test_mate_at_rule_50_boundary(self):
        lines = self.search("position fen 7k/5Q2/5K2/8/8/8/8/8 w - - 99 1", "go depth 2")
        self.assertTrue(any("score mate 1" in x for x in lines), lines)

    def test_invalid_fen_is_rejected(self):
        self.engine.send("position fen 8/8/8/8/8/8/8/8 w - - 0 1")
        self.assertIn("invalid FEN", self.engine.until("info string")[-1])
        lines = self.search("position startpos", "go depth 1")
        self.assertNotEqual(lines[-1], "bestmove 0000")

    def test_nnuetest_rejects_invalid_vectors(self):
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as vectors:
            vectors.write("8/8/8/8/8/8/8/8 w - - 0 1\t0\n")
            vectors.flush()
            result = subprocess.run([str(self.binary), "nnuetest", str(ROOT / "nnue_512.bin"), vectors.name],
                                    capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid FEN", result.stdout)

    def test_option_reload_and_game_position(self):
        self.engine.send("setoption name UseNNUE value false")
        self.assertIn("inactive", self.engine.until("info string")[-1])
        self.engine.send("setoption name EvalFile value " + str(Path(self.tmp.name) / "nnue_512.bin"))
        self.assertIn("loaded from", self.engine.until("info string")[-1])
        self.engine.send("setoption name UseNNUE value true")
        self.assertIn("active", self.engine.until("info string")[-1])
        lines = self.search("position fen " + FEN, "go searchmoves f7e7 depth 3")
        self.assertEqual(lines[-1], "bestmove f7e7")


if __name__ == "__main__":
    unittest.main(verbosity=2)
