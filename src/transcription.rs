use std::path::Path;

use anyhow::{Context, Result, bail};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::{Device, Segment};

pub fn transcribe(
    model: &Path,
    samples: &[f32],
    language: Option<&str>,
    device: Device,
) -> Result<Vec<Segment>> {
    let context = WhisperContext::new_with_params(model, context_parameters(device)?)
        .context("whisper.cpp could not load the model")?;
    let mut state = context
        .create_state()
        .context("whisper.cpp could not create a transcription state")?;
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });

    params.set_language(language);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_print_special(false);

    state
        .full(params, samples)
        .context("whisper.cpp transcription failed")?;

    let count = state.full_n_segments();
    let mut segments = Vec::with_capacity(count as usize);

    for index in 0..count {
        let segment = state
            .get_segment(index)
            .ok_or_else(|| anyhow::anyhow!("whisper.cpp could not retrieve segment {index}"))?;
        let text = segment
            .to_str()
            .with_context(|| format!("whisper.cpp could not read text for segment {index}"))?
            .to_owned();

        segments.push(Segment {
            start_centiseconds: segment.start_timestamp(),
            end_centiseconds: segment.end_timestamp(),
            text,
        });
    }

    Ok(segments)
}

fn context_parameters(device: Device) -> Result<WhisperContextParameters<'static>> {
    let use_gpu = match device {
        Device::Auto => cfg!(feature = "cuda"),
        Device::Cpu => false,
        Device::Cuda => {
            #[cfg(feature = "cuda")]
            {
                true
            }

            #[cfg(not(feature = "cuda"))]
            {
                bail!(
                    "--device cuda requires a CUDA-enabled build; rebuild with `cargo build --release --features cuda`"
                );
            }
        }
    };

    let mut parameters = WhisperContextParameters::default();
    parameters.use_gpu(use_gpu);
    Ok(parameters)
}
