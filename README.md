# Chess

A single-file C++17 chess engine with UCI, classical evaluation, and an optional
512-neuron NNUE network.

## Build and run

```sh
g++ -O3 -std=c++17 -pthread chess_engine_nnue512.cpp -o engine
./engine uci
```

The engine first looks for `nnue_512.bin` beside its executable, then in the
working directory. It reports the loaded path on stderr and in the UCI `uci`
response. If no network can be loaded, it reports that it is using classical
evaluation. To select a specific file, send e.g.:

```text
uci
setoption name EvalFile value /absolute/path/to/nnue_512.bin
isready
```

`UseNNUE` controls neural evaluation. `go` supports clocks, `movetime`, `depth`,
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

# Existing NNUE and move-generation checks
./engine nnuecheck
./engine nnuelazy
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

## Experimental NNUE v3: learned direct feature path

`fine_tune_nnue512_v3.ipynb` is a separate Colab experiment. It starts with your
existing **full 512 checkpoint**, adds a zero-initialized, trainable linear path
from the 768 input features to the output, and fine-tunes both paths. It does
not blend in the classical evaluator. The original v2 network remains usable
and is not overwritten. Zero initialization preserves the original float model
before training, rather than adding a material score on top of material already
learned by the network.

This is an experiment, **not a proven fix**. The learned path is not constrained
to make a queen worth more than a rook, and the existing quiet-position data may
not teach the desired behavior. The notebook deliberately does not generate
piece-removal examples with approximate labels: such examples can be illegal
or misleading. Independently labelled positions and held-out games are more
reliable for assessing or improving a candidate. The notebook's own validation
split can share games with its training data.

### Run the experiment

1. Open `fine_tune_nnue512_v3.ipynb` in Google Colab and select a GPU.
2. In the first settings cell, check `SOURCE_CHECKPOINT` points to your trusted
   `ckpt_full_512_b8.pt`. PyTorch checkpoint loading uses pickle: never load an
   untrusted checkpoint. The notebook writes its checkpoints and network to a
   separate Drive folder, `nnue_work_512_v3`.
3. Run all cells with `MODE = 'test'` first. Data must be downloaded and
   converted; run time and improvement are not guaranteed. Resuming uses only
   the separate v3 checkpoint; the source checkpoint's optimizer is not resumed.
   Source/data hashes and settings must match for a resume. If conversion is
   interrupted, follow the notebook's instructions to rebuild the experiment's
   shard directory to avoid duplicated or partial records.
4. Copy the resulting `nnue_512_v3_test.bin` and `nnue_v3_vectors_test.txt`
   from Drive. Rebuild the updated engine. Test it before playing games:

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
independent chess truth or proof of playing strength. Also compare against the
original using representative, independently labelled positions and paired
matches. Only then consider a longer run by setting `MODE = 'full'`; outputs and
checkpoints are separate for test and full modes. Full mode downloads substantial
data. Neither this workflow nor the proposed two-hour duration has been verified
on your Colab runtime.

The updated engine accepts the original v2 layout and v3. V3 appends 768 signed
little-endian int32 weights after the v2 payload, in units of 1/256 centipawns.
Its side-to-move linear term is `(sum_us - sum_them) / 512`, truncated toward
zero, and is added to the original quantized output. Both accumulators are
incrementally updated and checked during move/unmove and lazy evaluation.
Regression tests for the implementation:

```sh
python3 tests/v3_regression.py ./engine
# Requires NumPy: executes the notebook's export on synthetic weights.
python3 tests/notebook_v3_smoke.py ./engine
```

The smoke test does not run Colab, download data, train a network, or measure
its strength.

A tiny CPU execution check of the actual notebook training and export cells is
also available when PyTorch and NumPy are installed:

```sh
python3 tests/notebook_training_smoke.py ./engine
# Optionally use your own trusted v2 checkpoint rather than synthetic weights:
python3 tests/notebook_training_smoke.py ./engine /path/to/ckpt_full_512_b8.pt
```

It uses artificial data solely to check mechanics, not to produce a useful net;
it does not exercise Colab's GPU or data download/conversion.
