# Subforge

Subforge is a local video-to-SRT transcription CLI. It uses `ffprobe` and
`ffmpeg` to extract a 16 kHz mono WAV file, then transcribes it with
[`whisper.cpp`](https://github.com/ggml-org/whisper.cpp) through
[`whisper-rs`](https://crates.io/crates/whisper-rs). Audio and models remain on
your machine. Long recordings are processed in overlapping 30-second windows,
so PCM sample memory is bounded rather than growing with recording length.
Processing stops when a window reaches the end of the audio. The next window
owns captions that start in the overlap. Matching words in captions crossing
the boundary appear once, ignoring differences in case and surrounding
punctuation. The longest match wins, so "more and more" heard by both windows
appears once. Unmatched words are kept. Without word timestamps, a repeat that
straddles the seam, such as "No. No. No.", can lose one copy.
At a hard cutoff, a matching phrase with one different final word uses the next
window's version, which has more audio context.

## Requirements

- Rust 1.93 or newer
- `ffmpeg` and `ffprobe` on `PATH`
- A local GGML Whisper model compatible with whisper.cpp
- `libclang` available to the build process (required by `whisper-rs-sys`)

Build the portable CPU binary:

```sh
cargo build --release
```

To build with CUDA support, install a supported CUDA toolkit and build:

```sh
cargo build --release --features cuda
```

`--device auto` uses CUDA only in a binary built with the `cuda` feature.
`--device cuda` reports an error if CUDA support was not compiled in. Runtime
CUDA initialization errors are reported directly by whisper.cpp.

## Models

Subforge never downloads models. By default, a model name is resolved as:

```text
<model-directory>/ggml-<model-name>.bin
```

The default model name is `large-v3`, so Subforge looks for
`ggml-large-v3.bin`. The default model directory is:

| Platform | Directory |
| --- | --- |
| Windows | `%LOCALAPPDATA%\subforge\models` |
| macOS | `~/Library/Application Support/subforge/models` |
| Linux and other Unix | `$XDG_DATA_HOME/subforge/models`, or `~/.local/share/subforge/models` |

Set `SUBFORGE_MODEL_DIR` to override that directory. You can also pass an
explicit local model path to `--model`; this is the recommended option when
models are stored elsewhere. Obtain and verify model files through your
organization's approved source or the upstream whisper.cpp model instructions.

## Usage

```sh
subforge recording.mp4 --model D:\models\ggml-large-v3.bin
subforge recording.mp4 --output recording.en.srt --language en --device cpu
subforge recording.mp4 --model large-v3
```

Without `--output`, Subforge writes an adjacent `.srt` file, for example
`recording.mp4` becomes `recording.srt`. If that file already exists, Subforge
asks before replacing it; use `-y` or `--yes` to overwrite without prompting.
Run `subforge --help` for all options.
