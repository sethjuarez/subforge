use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result, bail};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::{Device, Segment};

const SAMPLE_RATE: usize = 16_000;
const CHUNK_SECONDS: usize = 30;
const OVERLAP_SECONDS: usize = 1;
const CHUNK_SAMPLES: usize = SAMPLE_RATE * CHUNK_SECONDS;
const OVERLAP_SAMPLES: usize = SAMPLE_RATE * OVERLAP_SECONDS;
const STEP_SAMPLES: usize = CHUNK_SAMPLES - OVERLAP_SAMPLES;

pub fn transcribe(
    model: &Path,
    mut wav: hound::WavReader<BufReader<File>>,
    language: Option<&str>,
    device: Device,
) -> Result<Vec<Segment>> {
    let context = WhisperContext::new_with_params(model, context_parameters(device)?)
        .context("whisper.cpp could not load the model")?;
    let mut segments = Vec::new();
    let sample_count = usize::try_from(wav.duration())
        .context("temporary WAV is too long to process on this platform")?;
    let mut overlap = Vec::new();

    eprintln!("Transcribing: 0%");

    for (start_sample, end_sample) in chunk_ranges(sample_count) {
        let chunk_length = end_sample - start_sample;
        let samples_to_read = chunk_length.saturating_sub(overlap.len());
        let mut samples = std::mem::take(&mut overlap);
        samples.extend(read_samples(&mut wav, samples_to_read)?);

        let mut state = context
            .create_state()
            .context("whisper.cpp could not create a transcription state")?;
        let mut chunk_segments = transcribe_chunk(&mut state, &samples, language)?;
        offset_segments(&mut chunk_segments, start_sample);

        segments.extend(
            chunk_segments
                .into_iter()
                .filter(|segment| segment_start_sample(segment) >= start_sample),
        );

        let completed_samples = if end_sample < sample_count {
            overlap = samples.split_off(STEP_SAMPLES);
            start_sample + STEP_SAMPLES
        } else {
            sample_count
        };

        eprintln!(
            "Transcribing: {}%",
            progress_percent(completed_samples, sample_count)
        );
    }

    if sample_count == 0 {
        eprintln!("Transcribing: 100%");
    }

    Ok(segments)
}

fn read_samples(
    wav: &mut hound::WavReader<BufReader<File>>,
    sample_count: usize,
) -> Result<Vec<f32>> {
    let samples: Vec<_> = wav
        .samples::<i16>()
        .take(sample_count)
        .map(|sample| {
            sample
                .map(pcm_to_f32)
                .context("failed while reading PCM samples from temporary WAV")
        })
        .collect::<Result<_>>()?;

    if samples.len() != sample_count {
        bail!(
            "temporary WAV ended after {} samples; expected {sample_count}",
            samples.len()
        );
    }

    Ok(samples)
}

fn pcm_to_f32(value: i16) -> f32 {
    if value == i16::MIN {
        -1.0
    } else {
        f32::from(value) / f32::from(i16::MAX)
    }
}

fn transcribe_chunk(
    state: &mut whisper_rs::WhisperState,
    samples: &[f32],
    language: Option<&str>,
) -> Result<Vec<Segment>> {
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

fn chunk_ranges(sample_count: usize) -> Vec<(usize, usize)> {
    if sample_count == 0 {
        return Vec::new();
    }

    let mut ranges = Vec::new();
    let mut start = 0_usize;
    loop {
        let end = start.saturating_add(CHUNK_SAMPLES).min(sample_count);
        ranges.push((start, end));
        if end == sample_count {
            break;
        }
        start += STEP_SAMPLES;
    }
    ranges
}

fn offset_segments(segments: &mut [Segment], sample_offset: usize) {
    let centisecond_offset = i64::try_from(sample_offset / (SAMPLE_RATE / 100))
        .expect("sample offsets must fit in an i64 timestamp");

    for segment in segments {
        segment.start_centiseconds += centisecond_offset;
        segment.end_centiseconds += centisecond_offset;
    }
}

fn segment_start_sample(segment: &Segment) -> usize {
    usize::try_from(segment.start_centiseconds.max(0))
        .unwrap_or(usize::MAX)
        .saturating_mul(SAMPLE_RATE / 100)
}

fn progress_percent(completed_samples: usize, total_samples: usize) -> usize {
    if total_samples == 0 {
        return 100;
    }

    (completed_samples.saturating_mul(100) / total_samples).min(100)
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

#[cfg(test)]
mod tests {
    use super::{
        CHUNK_SAMPLES, OVERLAP_SAMPLES, SAMPLE_RATE, STEP_SAMPLES, chunk_ranges, offset_segments,
        progress_percent,
    };
    use crate::Segment;

    #[test]
    fn creates_overlapping_ranges_for_long_audio() {
        let sample_count = CHUNK_SAMPLES + STEP_SAMPLES + 1;

        assert_eq!(
            chunk_ranges(sample_count),
            vec![
                (0, CHUNK_SAMPLES),
                (STEP_SAMPLES, STEP_SAMPLES + CHUNK_SAMPLES),
                (STEP_SAMPLES * 2, sample_count),
            ]
        );
        assert_eq!(CHUNK_SAMPLES - STEP_SAMPLES, OVERLAP_SAMPLES);
    }

    #[test]
    fn stops_after_the_first_window_that_reaches_eof() {
        assert!(chunk_ranges(0).is_empty());
        for sample_count in [1, STEP_SAMPLES, STEP_SAMPLES + 1, CHUNK_SAMPLES] {
            assert_eq!(chunk_ranges(sample_count), vec![(0, sample_count)]);
        }

        let sample_count = SAMPLE_RATE * 116 + 15_184;
        assert_eq!(
            chunk_ranges(sample_count),
            vec![
                (0, CHUNK_SAMPLES),
                (STEP_SAMPLES, STEP_SAMPLES + CHUNK_SAMPLES),
                (STEP_SAMPLES * 2, STEP_SAMPLES * 2 + CHUNK_SAMPLES),
                (STEP_SAMPLES * 3, sample_count),
            ]
        );
    }

    #[test]
    fn windows_always_include_new_samples_and_cover_the_entire_recording() {
        for step in 1..=10 {
            for tail in [0, 1, OVERLAP_SAMPLES - 1, OVERLAP_SAMPLES, OVERLAP_SAMPLES + 1] {
                let sample_count = step * STEP_SAMPLES + tail;
                let mut previous_end = 0;
                for (start, end) in chunk_ranges(sample_count) {
                    assert!(end > previous_end, "{sample_count}: redundant window");
                    assert!(start <= previous_end, "{sample_count}: missing samples");
                    assert!(end - start <= CHUNK_SAMPLES);
                    if previous_end > 0 {
                        assert_eq!(previous_end - start, OVERLAP_SAMPLES);
                    }
                    previous_end = end;
                }
                assert_eq!(previous_end, sample_count);
            }
        }
    }

    #[test]
    fn offsets_segment_timestamps_by_chunk_start() {
        let mut segments = vec![Segment {
            start_centiseconds: 10,
            end_centiseconds: 20,
            text: "cue".into(),
        }];

        offset_segments(&mut segments, SAMPLE_RATE * 29);

        assert_eq!(segments[0].start_centiseconds, 2_910);
        assert_eq!(segments[0].end_centiseconds, 2_920);
    }

    #[test]
    fn reports_bounded_progress_percentages() {
        assert_eq!(progress_percent(0, 100), 0);
        assert_eq!(progress_percent(49, 100), 49);
        assert_eq!(progress_percent(100, 100), 100);
        assert_eq!(progress_percent(200, 100), 100);
        assert_eq!(progress_percent(0, 0), 100);
    }
}
