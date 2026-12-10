# Chess

A single-file C++17 chess engine with UCI, classical evaluation, and NNUE
support for both the original 512-neuron network and Renegade's network.

## Build and run

```sh
g++ -O3 -march=native -std=c++17 -pthread chess_engine_nnue512.cpp -o engine
./engine uci
```

Compile on the machine where the engine will run: `-march=native` enables
CPU-specific instructions, including the AVX2 NNUE kernel when supported, but
the resulting binary may not run on older or different processors. For a
portable binary, remove `-march=native`; the engine retains its SSE2 and scalar
fallbacks. On the development host, the AVX2-enabled native build searched the
same 1,108,103 nodes about 19% faster on average than a native build with AVX2
disabled, over five paired depth-11 runs. This is a benchmark speed result, not
an Elo result.

The engine searches beside the executable first, then in the working directory.
Within each directory it tries `renegade-net-36.bin` first, then `nnue_512.bin`.
Thus the included Renegade network is the default when the engine is built and
run here. The engine reports the loaded path on stderr and in its UCI `uci`
response. If no network can be loaded, it reports that it is using classical
evaluation. To select the original or a v3 network without replacing any file:

```text
uci
setoption name EvalFile value /absolute/path/to/nnue_512.bin
isready
```

The original `nnue_512.bin` is unchanged, and the full trained candidate is
preserved separately as `nnue_512_v3_full.bin`. To use the new network explicitly,
set `EvalFile` to the absolute path of `renegade-net-36.bin`. Network switching
clears the search hash. The Renegade adapter changes evaluation and its
incremental accumulators, **not** the engine's move generator or search.

### Renegade network details

`renegade-net-36.bin` is from [Renegade v1.3.1](https://github.com/pkrisz99/Renegade/tree/v1.3.1),
by Krisztián Peőcz, distributed under MIT; see `LICENSE-Renegade.txt`.
SHA-256: `87cefa667e1cc99f181a8f7987e97de48c697fb51d13a9b80883275c38ec0a5c`.
Its unheadered little-endian binary is identified by its exact size (34,460,864
bytes); size alone cannot detect a same-size corrupt or unrelated file, so check
the SHA-256 when downloading or copying it. Other Renegade network versions are
not supported merely because they have the same size.

The evaluator implements king-bucket features, mirroring, SCReLU and material
scaling. Renegade's internal units are mapped using a **fixed experimental
370 units = 100 cp** for this engine's search heuristics; unlike Renegade's
move-dependent display normalization, this is independent of move number so
cached evaluations remain valid. The engine applies its existing rule-50
scaling once. This calibration and the effect on playing strength are not
validated by a rating match. The network is much larger and can reduce nodes per
second substantially; CPU, compiler flags and position matter.

`UseNNUE` controls neural evaluation. UCI `Hash` configures the transposition
table from 1 to 1024 MiB (default 96 MiB); resizing clears old search entries.
The table uses a power-of-two entry count, so the allocated amount is rounded
down to fit the requested size. `go` supports clocks, `movetime`, `depth`,
`nodes`, `searchmoves`, `ponder`, and `infinite`. If a `book.bin` Polyglot book
is present in the working directory, ordinary searches can play book moves;
explicit depth/node limits and `searchmoves` bypass the book.

Without `uci` as an argument, type `uci` at the prompt for UCI mode, or `play`
for interactive play.

## Tests

From the repository directory:

```sh
# Hashing, rules, search, and the reported game position
g++ -O2 -std=c++17 -pthread tests/regression.cpp -o /tmp/chess-regression
/tmp/chess-regression

# UCI integration tests (Python 3 and a C++17 compiler, no Python dependencies)
python3 tests/uci_regression.py

# Compare NNUE inference with an independent implementation of the trainer's formula
python3 tests/trainer_reference.py ./engine

# Original NNUE and move-generation checks
./engine nnuecheck nnue_512.bin
./engine nnuelazy nnue_512.bin

# Renegade reference vectors, incremental/lazy updates and network switching
python3 tests/renegade_regression.py ./engine
# More exhaustive depth-3 check (slower):
./engine nnuecheck renegade-net-36.bin 3
```

The trainer-reference test computes integer scores from the exported binary using
an independent implementation of the notebook's inference formula. It verifies
format and arithmetic compatibility, not the quality of the trained network or
the float-to-integer quantisation error. For validation against the exact
training run, use the reference vectors saved by the notebook on Google Drive:

```sh
./engine nnuetest nnue_512.bin /path/to/nnue_test_vectors_500m.txt
```

To compare the two candidate moves from the reported game in fresh searches:

```sh
python3 tests/diagnose_position.py ./engine 13
# Or compare another network without replacing the default:
python3 tests/diagnose_position.py ./engine 13 /path/to/nnue_512_test.bin
```

These are engine search scores, not independent reference evaluations.

## Experimental NNUE v3: Stockfish-teacher fine-tuning

`fine_tune_nnue512_v3.ipynb` starts from the user's trusted full 512
checkpoint and adds a zero-initialized, trainable direct feature path. It mixes
the original general training records with a separate loss for Stockfish-labelled
positions. The exported engine uses **only NNUE**; Stockfish is not used for
runtime evaluation. The original checkpoint, v2 network and previous v3 test
artifacts are not overwritten.

This is a pilot, not a guaranteed fix or strength improvement. Stockfish's
normalized centipawns may not be calibrated to the original Leela scores. The
teacher source is generated self-play, not a representative sample of all chess;
small teacher sets can be heavily oversampled. By default quiet descendants of
the reported game are also teacher-labelled training positions, so that game is
not an independent test. The position immediately after 43.Rxd8 can have a
forcing capture and is not assumed to be a quiet training target. The notebook prints how often
teacher positions are drawn and reports original-versus-candidate metrics on
separate teacher validation and test games, including an imbalance/rook-endgame
subset. Teacher games and identical NNUE input positions do not cross those
teacher splits, but may overlap the original network's training or the general
training corpus. The original general validation slice can also share games
with general training. Teacher validation loss and static-versus-search score
differences are not a substitute for independent positions and paired matches.

### Run the pilot

1. Open `fine_tune_nnue512_v3.ipynb` in Google Colab and select a GPU.
2. Verify `SOURCE_CHECKPOINT` points to your trusted `ckpt_full_512_b8.pt`.
   PyTorch checkpoint loading uses pickle: never load an untrusted checkpoint.
   New experiment artifacts go to `nnue_work_512_v3_teacher` on Drive.
3. Leave `MODE = 'test'` and run the cells in order. The teacher cell runs
   **before** the large general-data download. It installs python-chess if
   necessary and downloads a pinned official Stockfish 17.1 Linux binary, or
   uses the trusted executable specified by `STOCKFISH_PATH`. Stockfish
   self-play and labels run on the CPU; GPU training is separate. The cell
   benchmarks label search, prints game-by-game progress and an approximate
   remaining time, and resumes completed games if interrupted. Search and
   generation time are highly hardware-dependent.
4. After export, rebuild the updated engine, then check the file and compare it
   with the original. Copy the test binary and vectors from the new Drive folder:

```sh
./engine nnuetest /path/to/nnue_512_v3_test.bin /path/to/nnue_v3_vectors_test.txt
./engine nnuecheck /path/to/nnue_512_v3_test.bin
./engine nnuelazy /path/to/nnue_512_v3_test.bin
python3 tests/material_diagnostic.py ./engine nnue_512.bin --depth 4
python3 tests/material_diagnostic.py ./engine /path/to/nnue_512_v3_test.bin --depth 4
python3 tests/diagnose_position.py ./engine 13 /path/to/nnue_512_v3_test.bin
```

`material_diagnostic.py` reports *both* static NNUE and fixed-depth search
scores, from the side to move. Its artificial positions are probes, not
independent chess truth or proof of playing strength. Compare representative
independently labelled positions and play paired matches before adopting a net.

To assess the cost of a full run, set `MODE = 'full'` but leave
`CONFIRM_FULL_TEACHER = False`, then run through the teacher cell. It prints a
label-search benchmark and intentionally stops. The estimate excludes self-play,
download, data conversion and GPU training; actual time can differ substantially.
Set the confirmation to `True` only when ready. To benchmark without building
data in either mode, set `TEACHER_BENCHMARK_ONLY = True`. Full mode starts from
the original checkpoint, not the test-mode checkpoint, and downloads substantial
training data. If the general-data conversion is interrupted, follow the
notebook's instructions to rebuild **only** this experiment's shard directory
before retrying; its converter appends to shards. Teacher data has separate
per-game resume protection and settings/source identity checks.

The updated engine accepts the original v2 layout and v3. V3 appends 768 signed
little-endian int32 weights after the v2 payload, in units of 1/256 centipawns.
Its side-to-move linear term is `(sum_us - sum_them) / 512`, truncated toward
zero, and is added to the original quantized output. Both accumulators are
incrementally updated and checked during move/unmove and lazy evaluation.

### Regression tests

```sh
python3 tests/v3_regression.py ./engine
# Requires NumPy: executes the notebook export on synthetic weights.
python3 tests/notebook_v3_smoke.py ./engine
# Requires Python zstandard: tests prefix unpacking, including corruption.
python3 tests/zstd_notebook_smoke.py
# Requires python-chess and a trusted UCI-compatible Stockfish executable.
python3 tests/teacher_pipeline_smoke.py /path/to/stockfish
# Requires PyTorch, NumPy and python-chess; uses tiny synthetic general data.
python3 tests/notebook_training_smoke.py ./engine
# Optionally test the user's trusted checkpoint and real local Stockfish labels.
python3 tests/notebook_training_smoke.py ./engine /path/to/ckpt_full_512_b8.pt /path/to/stockfish
```

The smoke tests check mechanics, not playing strength; they do not exercise
Colab's GPU or the full dataset download/conversion.
