# Valkyrie

A chess engine in the style of [Leela Chess Zero](https://lczero.org), written in Rust. A neural
network judges positions on the GPU and a Monte Carlo tree search decides what to look at next.
It reads lc0's network files, speaks UCI, plays against itself to make training data, and
includes a trainer.

## Quick start

```
cargo build --release
./target/release/valkyrie                 # UCI engine, point your chess GUI here
./target/release/valkyrie bench           # search speed
```

The engine looks for a network in the working directory, in `networks/`, and next to its binary. It uses
`BT4-1024x15x32h-swa-6147500-policytune-332.pb.gz` if it is there, and otherwise the newest `.pb.gz`. Use
`WeightsFile` to choose another, such as the much smaller and faster `networks/starter-10x128.pb.gz`.

On Windows and Linux the GPU backend needs an NVIDIA GPU and, at run time, NVRTC and cuBLAS from the
[CUDA 13 toolkit](https://developer.nvidia.com/cuda-downloads) on the library path. Building the engine needs neither.
Without cuBLAS it still runs, several times slower. Other GPUs are only supported on macOS, through Metal;
`--Backend=cpu` works everywhere.

## What it does

**Networks.** Loads lc0 protobuf files: classical and SE residual networks, and transformers (smolgen,
positional maps, dense embeddings, multiple heads), with classical, convolutional or attention
policy, WDL or scalar values, and moves-left heads, in every lc0 input format.

**GPU.** Runs on CUDA on Windows and Linux, and on Metal through wgpu on macOS, without Python. Kernels are
generated for each network: Winograd convolutions, matrix products on the GPU's matrix units (with cuBLAS
on CUDA), 16-bit floats, and fused activations. There is a plain-CPU backend too, which doubles as the
reference in the tests.

**Search.** PUCT with lc0's parameters, large batches with collision handling, proven wins, draws and losses
carried up the tree, tree reuse between moves, a position cache, Syzygy tablebases, moves-left
preference, time management with early stopping, pondering, MultiPV, `searchmoves`, `go mate`, and Chess960.

**Training.** Batched self-play, bootstrapping from any UCI engine, lc0 V6 training data, and a GPU trainer that
writes lc0-format networks.

## Commands

`valkyrie help` lists everything. All UCI options also work on the command line:

```
valkyrie bench --WeightsFile=net.pb.gz --Backend=gpu --MinibatchSize=256
valkyrie backendbench                     # raw network speed by batch size
valkyrie describe                         # architecture of a network file
valkyrie match --b=stockfish --b.UCI_LimitStrength=true --b.UCI_Elo=2000 \
                --tc=10+0.1 --games=100 --openings=book.epd --pgn=games.pgn
```

Options people usually change:

| Option | Default | Meaning |
|---|---|---|
| `WeightsFile` | autodiscover | network file; BT4 if present, otherwise the newest |
| `Backend` | `gpu` | `gpu`, `gpu-f32`, `gpu-portable` (no matrix units) or `cpu` |
| `MinibatchSize` | 0 | positions per batch; 0 picks one for the network |
| `NNCacheSize` | 1000000 | evaluations kept |
| `SyzygyPath` | empty | tablebase directories, separated by `:` (`;` on Windows) |
| `RamLimitMb` | 0 | stop searching when the tree gets this large; 0 is unlimited |
| `PolicyHead`, `ValueHead` | `vanilla`, `winner` | heads of multi-head networks |
| `VerboseMoveStats` | false | print statistics of every root move |

Without a GUI, the non-UCI commands `d`, `eval` and `fen` are handy at the prompt.

## Training a network

```
# 1. Data: either from a strong engine ...
valkyrie teach --engine=stockfish --games=100000 --out=data/teach
#    ... or from self-play with the current network.
valkyrie selfplay --games=10000 --visits=400 --out=data/selfplay

# 2. Train. The network is written at every fifth report; --resume continues a stopped run.
cargo run --release -p valkyrie-trainer -- --data=data/teach,data/selfplay \
    --out=networks/mine.pb.gz --blocks=10 --width=128 --steps=50000

# 3. Compare.
valkyrie match --a.WeightsFile=networks/mine.pb.gz --b.WeightsFile=networks/old.pb.gz \
    --nodes=800 --openings=book.epd
```

Games published by [lc0](https://storage.lczero.org/files/training_data/) work too: put the `.tar` files in a
folder and pass it to `--data`. They need not be unpacked. Only version 6 data can be read.

The trainer makes SE residual networks. After every export it loads the file with the engine and fails if the
outputs differ from the trained model.

## The starter network

`networks/starter-10x128.pb.gz` is a small 10x128 network trained from scratch with the tools above: 24,000 steps of 1024
positions from 120,000 games labelled by Stockfish 19 at 2,000 nodes per move. It picks Stockfish's move in 33.8% of
held-out positions without any search.

Results on an Apple M1 Max at 10 s + 0.1 s per move, 60 games each, against Stockfish 19 with `UCI_LimitStrength`:

| `UCI_Elo` | Won | Drawn | Lost | Elo difference (95%) |
|---|---|---|---|---|
| 2200 | 47 | 4 | 9 | +260 ± 116 |
| 2600 | 33 | 12 | 15 | +108 ± 83 |
| 3000 | 2 | 15 | 43 | -290 ± 93 |

That is about 2700 on Stockfish's approximate scale, which is not a human or rating-list Elo. Two games shared the
GPU, and the early-stop rule was changed slightly afterwards (+7 ± 58 Elo against the version measured here).

## Not verified, not included

- One published lc0 network has been loaded and played with: `BT4-1024x15x32h-swa-6147500-policytune-332`. On 13
  positions the CPU and `gpu-f32` backends match lc0 v0.33.0-rc0 (blas) within 0.04 percentage points of policy and
  0.003 of Q; the default 16-bit GPU mode within 1.2 points and 0.009. Other real networks, and training data
  published by lc0, have not been tried.
- That network runs at roughly 300 to 400 positions/s in batches of 32 on an M1 Max when the GPU is rested, and nearer
  250 under sustained load, where lc0's Metal backend measured 210 to 350. Measure with
  `backendbench --batch=32 --seconds=8`, alternating the programs: short runs are misleading.
- An RTX 3090 on Windows runs that network at about 3,000 positions/s in batches of 128, and the starter network at
  about 92,000.
- macOS with Metal and Windows with CUDA have been run. Linux uses the same CUDA code but is untested.
- lc0's WDL contempt is not implemented.

## Code

| Path | |
|---|---|
| `src/chess` | board, magic-bitboard move generation, notation, game history |
| `src/nn` | lc0 files, input planes, policy indices, network graph, GPU and CPU backends |
| `src/search` | tree, workers and controller, time management, cache |
| `src/uci.rs`, `src/main.rs` | protocol and command line |
| `src/selfplay.rs`, `src/teach.rs`, `src/trainingdata.rs` | training data |
| `src/matchplay.rs` | engine matches |
| `trainer` | the trainer, built on [burn](https://burn.dev) |

`cargo test --release` checks move generation against known perft counts and against shakmaty, every network
architecture on the GPU against the CPU reference, and the search. Set `SYZYGY_PATH` to include
the tablebase tests.

## License

GPL-3.0-or-later, as required by the shakmaty libraries.
