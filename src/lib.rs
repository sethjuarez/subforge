mod audio;
mod cli;
mod model;
mod srt;
mod transcription;

use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use tempfile::NamedTempFile;

pub use cli::{Cli, Device, default_output_path};
pub use srt::{Segment, format_srt, format_timestamp};

use audio::{extract_audio, open_pcm_wav, probe_input};
use model::resolve_model;
use transcription::transcribe;

pub fn run(cli: Cli) -> Result<()> {
    validate_language(cli.language.as_deref())?;
    validate_input(&cli.input)?;

    let output = cli.output_path();
    let overwrite = prepare_output(&cli.input, &output, cli.yes)?;
    let model = resolve_model(&cli.model)?;

    probe_input(&cli.input)?;

    let temporary_wav = tempfile::Builder::new()
        .prefix("subforge-")
        .suffix(".wav")
        .tempfile()
        .context("failed to create a temporary WAV path")?
        .into_temp_path();

    extract_audio(&cli.input, temporary_wav.as_ref())?;
    let wav = open_pcm_wav(temporary_wav.as_ref())?;
    let segments = transcribe(&model, wav, cli.language.as_deref(), cli.device)?;
    write_srt(&output, &segments, overwrite)?;

    println!("Wrote {}", output.display());
    Ok(())
}

fn validate_input(path: &Path) -> Result<()> {
    let metadata = fs::metadata(path).with_context(|| {
        format!(
            "input video does not exist or cannot be read: {}",
            path.display()
        )
    })?;

    if !metadata.is_file() {
        bail!("input path is not a regular file: {}", path.display());
    }

    Ok(())
}

fn prepare_output(input: &Path, output: &Path, yes: bool) -> Result<bool> {
    if input == output {
        bail!("output path must not be the same as the input video");
    }

    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    let metadata = fs::metadata(parent).with_context(|| {
        format!(
            "output directory does not exist or cannot be accessed: {}",
            parent.display()
        )
    })?;

    if !metadata.is_dir() {
        bail!("output parent is not a directory: {}", parent.display());
    }

    if !output.exists() {
        return Ok(false);
    }

    if paths_refer_to_same_file(input, output)? {
        bail!(
            "output path refers to the input video: {}",
            output.display()
        );
    }

    if yes {
        return Ok(true);
    }

    if !io::stdin().is_terminal() {
        bail!(
            "output already exists: {} (pass --yes to overwrite it in a non-interactive session)",
            output.display()
        );
    }

    let mut stderr = io::stderr().lock();
    write!(
        stderr,
        "Output already exists: {}. Overwrite? [y/N] ",
        output.display()
    )
    .context("failed to write overwrite prompt")?;
    stderr.flush().context("failed to flush overwrite prompt")?;

    let mut response = String::new();
    io::stdin()
        .read_line(&mut response)
        .context("failed to read overwrite confirmation")?;

    if is_affirmative(&response) {
        Ok(true)
    } else {
        bail!("output was not overwritten: {}", output.display());
    }
}

fn paths_refer_to_same_file(input: &Path, output: &Path) -> Result<bool> {
    same_file::is_same_file(input, output).context("failed to compare input and output files")
}

fn validate_language(language: Option<&str>) -> Result<()> {
    let Some(language) = language else {
        return Ok(());
    };

    if language.is_empty()
        || !language
            .bytes()
            .all(|character| character.is_ascii_alphabetic())
    {
        bail!(
            "language must be a Whisper language code containing letters only, such as `en` or `es`"
        );
    }

    Ok(())
}

fn write_srt(output: &Path, segments: &[Segment], overwrite: bool) -> Result<()> {
    let contents = format_srt(segments);
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    let mut temporary = NamedTempFile::new_in(parent)
        .with_context(|| format!("failed to create temporary output in {}", parent.display()))?;

    temporary
        .write_all(contents.as_bytes())
        .with_context(|| format!("failed to write temporary SRT for {}", output.display()))?;
    temporary
        .flush()
        .with_context(|| format!("failed to flush temporary SRT for {}", output.display()))?;

    let persisted = if overwrite {
        temporary.persist(output).map_err(|error| error.error)
    } else {
        temporary
            .persist_noclobber(output)
            .map_err(|error| error.error)
    };
    persisted.with_context(|| {
        format!(
            "failed to finalize SRT output at {} (it may have been created by another process)",
            output.display()
        )
    })?;

    Ok(())
}

fn is_affirmative(response: &str) -> bool {
    matches!(response.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use clap::Parser;

    use super::{Cli, Device, default_output_path, paths_refer_to_same_file, validate_language};

    #[test]
    fn cli_uses_large_v3_and_auto_device_by_default() {
        let cli = Cli::try_parse_from(["subforge", "lecture.mp4"]).expect("CLI should parse");

        assert_eq!(cli.model, "large-v3");
        assert_eq!(cli.device, Device::Auto);
        assert_eq!(
            cli.output_path(),
            default_output_path(Path::new("lecture.mp4"))
        );
    }

    #[test]
    fn cli_accepts_explicit_options() {
        let cli = Cli::try_parse_from([
            "subforge",
            "lecture.mp4",
            "--output",
            "captions.srt",
            "--yes",
            "--model",
            "C:\\models\\ggml-large-v3.bin",
            "--language",
            "en",
            "--device",
            "cpu",
        ])
        .expect("CLI should parse");

        assert_eq!(cli.output_path(), PathBuf::from("captions.srt"));
        assert!(cli.yes);
        assert_eq!(cli.device, Device::Cpu);
    }

    #[test]
    fn default_output_replaces_only_the_last_extension() {
        assert_eq!(
            default_output_path(Path::new("my.recording.mkv")),
            PathBuf::from("my.recording.srt")
        );
        assert_eq!(
            default_output_path(Path::new("recording")),
            PathBuf::from("recording.srt")
        );
    }

    #[test]
    fn language_validation_rejects_non_codes() {
        assert!(validate_language(Some("en")).is_ok());
        assert!(validate_language(Some("en-US")).is_err());
        assert!(validate_language(Some("")).is_err());
    }

    #[test]
    fn overwrite_confirmation_accepts_only_yes_responses() {
        assert!(super::is_affirmative("y"));
        assert!(super::is_affirmative(" YES\n"));
        assert!(!super::is_affirmative(""));
        assert!(!super::is_affirmative("n"));
    }

    #[test]
    fn detects_hard_link_output_aliases() {
        let directory = tempfile::tempdir().expect("temporary directory should be created");
        let input = directory.path().join("recording.mp4");
        let output = directory.path().join("recording.srt");
        fs::write(&input, "input").expect("input file should be created");
        fs::hard_link(&input, &output).expect("hard link should be created");

        assert!(paths_refer_to_same_file(&input, &output).expect("metadata should be readable"));
    }
}
