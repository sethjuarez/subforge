use std::path::PathBuf;

use clap::{Parser, ValueEnum};

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum Device {
    /// Use CUDA when this binary was built with CUDA support; otherwise use the CPU.
    Auto,
    /// Always use the CPU.
    Cpu,
    /// Require a binary built with CUDA support.
    Cuda,
}

#[derive(Debug, Parser)]
#[command(
    name = "subforge",
    version,
    about = "Create a local SRT transcript from a video file",
    after_help = "Models are never downloaded automatically. Pass --model /path/to/ggml-model.bin or place ggml-<name>.bin in the documented model directory."
)]
pub struct Cli {
    /// Local video or audio input file.
    pub input: PathBuf,

    /// SRT output path. Defaults to the input path with a .srt extension.
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Overwrite an existing SRT output without prompting.
    #[arg(short = 'y', long)]
    pub yes: bool,

    /// Local GGML model path, or a model name resolved from the model directory.
    #[arg(short, long, default_value = "large-v3")]
    pub model: String,

    /// Optional Whisper language code, such as en or es. Detection is used when omitted.
    #[arg(short, long)]
    pub language: Option<String>,

    /// Device used by whisper.cpp.
    #[arg(long, value_enum, default_value_t = Device::Auto)]
    pub device: Device,
}

impl Cli {
    pub fn output_path(&self) -> PathBuf {
        self.output
            .clone()
            .unwrap_or_else(|| default_output_path(&self.input))
    }
}

pub fn default_output_path(input: &std::path::Path) -> PathBuf {
    input.with_extension("srt")
}
