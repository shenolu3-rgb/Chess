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
