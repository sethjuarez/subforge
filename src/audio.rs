use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};

pub fn probe_input(input: &Path) -> Result<()> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(input)
        .output()
        .context("failed to start ffprobe; install ffmpeg (which includes ffprobe) and ensure it is on PATH")?;

    if !output.status.success() {
        bail!(
            "ffprobe could not read {}: {}",
            input.display(),
            command_error(&output.stderr)
        );
    }

    let duration = String::from_utf8_lossy(&output.stdout);
    let seconds = duration.trim().parse::<f64>().with_context(|| {
        format!(
            "ffprobe did not return a usable duration for {}; verify that it is a supported media file",
            input.display()
        )
    })?;

    if !seconds.is_finite() || seconds <= 0.0 {
        bail!(
            "ffprobe reported an invalid duration for {}; verify that it is a non-empty media file",
            input.display()
        );
    }

    Ok(())
}

pub fn extract_audio(input: &Path, output: &Path) -> Result<()> {
    let result = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-y", "-i"])
        .arg(input)
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(output)
        .output()
        .context("failed to start ffmpeg; install ffmpeg and ensure it is on PATH")?;

    if !result.status.success() {
        bail!(
            "ffmpeg could not extract 16 kHz mono audio from {}: {}",
            input.display(),
            command_error(&result.stderr)
        );
    }

    Ok(())
}

pub fn read_pcm_wav(path: &Path) -> Result<Vec<f32>> {
    let reader = hound::WavReader::open(path).with_context(|| {
        format!(
            "ffmpeg did not produce a readable WAV file at {}",
            path.display()
        )
    })?;
    let spec = reader.spec();

    if spec.channels != 1
        || spec.sample_rate != 16_000
        || spec.bits_per_sample != 16
        || spec.sample_format != hound::SampleFormat::Int
    {
        bail!(
            "ffmpeg produced unsupported WAV format ({} channels, {} Hz, {}-bit {:?}); expected mono 16 kHz signed 16-bit PCM",
            spec.channels,
            spec.sample_rate,
            spec.bits_per_sample,
            spec.sample_format
        );
    }

    reader
        .into_samples::<i16>()
        .map(|sample| {
            sample
                .map(|value| {
                    if value == i16::MIN {
                        -1.0
                    } else {
                        f32::from(value) / f32::from(i16::MAX)
                    }
                })
                .context("failed while reading PCM samples from temporary WAV")
        })
        .collect()
}

fn command_error(stderr: &[u8]) -> String {
    let message = String::from_utf8_lossy(stderr);
    let message = message.trim();

    if message.is_empty() {
        "the command exited without diagnostic output".to_owned()
    } else {
        message.chars().take(2_000).collect()
    }
}
