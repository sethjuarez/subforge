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

        let primary_end = if end_sample < sample_count {
            start_sample + STEP_SAMPLES
        } else {
            sample_count
        };
        retain_window_segments(&mut chunk_segments, start_sample, primary_end);
        append_chunk(&mut segments, chunk_segments, start_sample);

        if end_sample < sample_count {
            overlap = samples.split_off(STEP_SAMPLES);
        }

        eprintln!(
            "Transcribing: {}%",
            progress_percent(primary_end, sample_count)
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

fn retain_window_segments(segments: &mut Vec<Segment>, start_sample: usize, end_sample: usize) {
    // The next window owns cues that begin in the trailing overlap.
    segments.retain(|segment| {
        let start = usize::try_from(segment.start_centiseconds.max(0))
            .unwrap_or(usize::MAX)
            .saturating_mul(SAMPLE_RATE / 100);
        start >= start_sample && start < end_sample
    });
}

fn append_chunk(segments: &mut Vec<Segment>, chunk: Vec<Segment>, start_sample: usize) {
    let boundary = (start_sample / (SAMPLE_RATE / 100)) as i64;
    let previous_end = segments
        .last()
        .map_or(0, |segment| segment.end_centiseconds);
    let overlap_end = previous_end.min(boundary + (OVERLAP_SECONDS * 100) as i64);
    let previous_start = segments
        .iter()
        .rposition(|segment| segment.end_centiseconds <= boundary)
        .map_or(0, |index| index + 1);
    let previous_words: Vec<_> = segments[previous_start..]
        .iter()
        .flat_map(|segment| normalized_words(&segment.text))
        .collect();
    let next_words: Vec<_> = chunk
        .iter()
        .take_while(|segment| segment.start_centiseconds < overlap_end)
        .flat_map(|segment| normalized_words(&segment.text))
        .collect();
    let mut duplicate_words = (1..=previous_words.len().min(next_words.len()))
        .rev()
        .find(|&count| previous_words[previous_words.len() - count..] == next_words[..count])
        .unwrap_or(0);

    // A hard cutoff can turn "my plan" into "my planet". Prefer the continuation
    // only when at least two preceding words agree and just the final word differs.
    if duplicate_words == 0 && previous_end == boundary + (OVERLAP_SECONDS * 100) as i64 {
        let matching_words = (2..=previous_words.len().min(next_words.len()).saturating_sub(1))
            .rev()
            .find(|&count| {
                previous_words[previous_words.len() - count - 1..previous_words.len() - 1]
                    == next_words[..count]
            });
        if let Some(count) = matching_words {
            remove_cutoff_suffix(segments, count + 1, boundary);
            segments.extend(chunk);
            return;
        }
    }

    for mut segment in chunk {
        if duplicate_words > 0 {
            let mut trim_end = 0;
            for part in segment.text.split_inclusive(char::is_whitespace) {
                let is_word = !normalize_word(part.trim()).is_empty();
                if duplicate_words == 0 && is_word {
                    break;
                }
                trim_end += part.len();
                if is_word {
                    duplicate_words -= 1;
                }
            }
            segment.text = segment.text[trim_end..].trim_start().to_owned();
            if segment.text.is_empty() {
                continue;
            }
            segment.start_centiseconds = segment.start_centiseconds.max(previous_end);
        }
        segments.push(segment);
    }
}

fn remove_cutoff_suffix(segments: &mut Vec<Segment>, mut words: usize, boundary: i64) {
    while words > 0 {
        let segment = segments
            .last_mut()
            .expect("matched suffix must exist in the preceding segments");
        let mut text = segment.text.trim_end();
        while words > 0 && !text.is_empty() {
            let start = text.rfind(char::is_whitespace).unwrap_or(0);
            if !normalize_word(text[start..].trim()).is_empty() {
                words -= 1;
            }
            text = text[..start].trim_end();
        }
        if text.is_empty() {
            segments.pop();
        } else {
            segment.text = text.to_owned();
            segment.end_centiseconds = segment.end_centiseconds.min(boundary);
        }
    }
}

fn normalized_words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split_whitespace()
        .map(normalize_word)
        .filter(|word| !word.is_empty())
}

fn normalize_word(word: &str) -> String {
    word.trim_matches(|character: char| !character.is_alphanumeric())
        .to_lowercase()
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
        CHUNK_SAMPLES, OVERLAP_SAMPLES, SAMPLE_RATE, STEP_SAMPLES, append_chunk, chunk_ranges,
        offset_segments, progress_percent, retain_window_segments,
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
            for tail in [
                0,
                1,
                OVERLAP_SAMPLES - 1,
                OVERLAP_SAMPLES,
                OVERLAP_SAMPLES + 1,
            ] {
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

    fn segment(start: i64, end: i64, text: &str) -> Segment {
        Segment {
            start_centiseconds: start,
            end_centiseconds: end,
            text: text.to_owned(),
        }
    }

    #[test]
    fn removes_boundary_phrase_without_losing_the_new_words() {
        let previous = segment(2_700, 3_000, "Thank you for helping me pick the best");
        let mut segments = vec![previous.clone()];
        append_chunk(
            &mut segments,
            vec![segment(
                2_900,
                3_400,
                "me pick the best model for this plan.",
            )],
            STEP_SAMPLES,
        );
        assert_eq!(
            segments,
            vec![previous, segment(3_000, 3_400, "model for this plan.")]
        );
    }

    #[test]
    fn matches_case_and_punctuation_across_multiple_cues() {
        let mut segments = vec![
            segment(2_800, 2_950, "on the side,"),
            segment(2_950, 3_000, "it's letting me know."),
        ];
        let previous = segments.clone();
        append_chunk(
            &mut segments,
            vec![
                segment(2_900, 2_950, "Side! It's"),
                segment(2_950, 2_990, "letting me"),
                segment(2_990, 3_400, "know that it needs my input."),
            ],
            STEP_SAMPLES,
        );
        assert_eq!(&segments[..2], &previous);
        assert_eq!(
            segments[2],
            segment(3_000, 3_400, "that it needs my input.")
        );
        assert_eq!(segments.len(), 3);
    }

    #[test]
    fn removes_a_fully_duplicated_cue_and_keeps_the_following_cue() {
        let previous = segment(2_800, 3_000, "Send it off.");
        let following = segment(3_000, 3_400, "Then open the editor.");
        let mut segments = vec![previous.clone()];
        append_chunk(
            &mut segments,
            vec![segment(2_900, 3_000, "send it off!"), following.clone()],
            STEP_SAMPLES,
        );
        assert_eq!(segments, vec![previous, following]);
    }

    #[test]
    fn replaces_a_cutoff_word_when_the_preceding_phrase_matches() {
        let mut segments = vec![segment(2_800, 3_000, "Earlier words. And my planet.")];
        append_chunk(
            &mut segments,
            vec![segment(2_900, 3_400, "And my plan is ready.")],
            STEP_SAMPLES,
        );
        assert_eq!(
            segments,
            vec![
                segment(2_800, 2_900, "Earlier words."),
                segment(2_900, 3_400, "And my plan is ready."),
            ]
        );
    }

    #[test]
    fn replaces_a_cutoff_phrase_split_across_cues() {
        let mut segments = vec![
            segment(2_700, 2_920, "Earlier words. Or more"),
            segment(2_920, 3_000, "likely cope"),
        ];
        append_chunk(
            &mut segments,
            vec![segment(2_900, 3_400, "Or more likely Copilot did.")],
            STEP_SAMPLES,
        );
        assert_eq!(
            segments,
            vec![
                segment(2_700, 2_900, "Earlier words."),
                segment(2_900, 3_400, "Or more likely Copilot did."),
            ]
        );
    }

    #[test]
    fn requires_a_hard_cutoff_and_two_matching_words_to_replace_a_suffix() {
        for (end, old, new) in [
            (2_990, "And my planet.", "And my plan is ready."),
            (3_000, "My planet.", "My plan is ready."),
            (3_000, "And my other planet.", "And my plan is ready."),
        ] {
            let previous = segment(2_800, end, old);
            let next = segment(2_900, 3_400, new);
            let mut segments = vec![previous.clone()];
            append_chunk(&mut segments, vec![next.clone()], STEP_SAMPLES);
            assert_eq!(segments, vec![previous, next]);
        }
    }

    #[test]
    fn handles_a_single_repeated_word_and_unicode_word_boundaries() {
        let mut segments = vec![segment(2_800, 3_000, "software engineer.")];
        append_chunk(
            &mut segments,
            vec![segment(2_900, 3_400, "engineer, not just for code.")],
            STEP_SAMPLES,
        );
        assert_eq!(segments[1], segment(3_000, 3_400, "not just for code."));

        let mut segments = vec![segment(2_800, 3_000, "A caf\u{e9}.")];
        append_chunk(
            &mut segments,
            vec![segment(
                2_900,
                3_400,
                "CAF\u{c9},\n\u{2014} d\u{e9}j\u{e0} vu.",
            )],
            STEP_SAMPLES,
        );
        assert_eq!(segments[1].text, "d\u{e9}j\u{e0} vu.");
    }

    #[test]
    fn preserves_repetition_outside_the_overlap_and_within_a_chunk() {
        for (previous_end, next_start) in [(2_900, 2_900), (2_950, 2_950), (3_000, 3_100)] {
            let previous = segment(2_800, previous_end, "Very good.");
            let next = segment(next_start, 3_400, "Very good. Very, very good.");
            let mut segments = vec![previous.clone()];
            append_chunk(&mut segments, vec![next.clone()], STEP_SAMPLES);
            assert_eq!(segments, vec![previous, next]);
        }
        let repeated = vec![
            segment(0, 100, "Very good."),
            segment(100, 200, "Very good."),
        ];
        let mut segments = Vec::new();
        append_chunk(&mut segments, repeated.clone(), 0);
        assert_eq!(segments, repeated);
    }

    #[test]
    fn removes_the_longest_repeated_phrase_heard_by_both_windows() {
        let previous = segment(2_782, 3_000, "better over time and I can more and more");
        let mut segments = vec![previous.clone()];
        append_chunk(
            &mut segments,
            vec![segment(
                2_900,
                3_154,
                "more and more efficiently automate my SDLC.",
            )],
            STEP_SAMPLES,
        );
        assert_eq!(
            segments,
            vec![
                previous,
                segment(3_000, 3_154, "efficiently automate my SDLC.")
            ]
        );
    }

    #[test]
    fn preserves_unmatched_boundary_words_and_empty_chunks() {
        let previous = segment(2_800, 3_000, "Here is my plan.");
        let next = segment(2_900, 3_400, "Please open the editor.");
        let mut segments = vec![previous.clone()];
        append_chunk(&mut segments, Vec::new(), STEP_SAMPLES);
        append_chunk(&mut segments, vec![next.clone()], STEP_SAMPLES);
        assert_eq!(segments, vec![previous, next]);
    }

    #[test]
    fn ignores_whisper_segments_timestamped_before_the_current_window() {
        let previous = segment(2_800, 3_000, "me pick the best");
        let mut segments = vec![previous.clone()];
        let mut chunk = vec![
            segment(2_899, 3_000, "unreliable timestamp"),
            segment(2_900, 3_400, "me pick the best model."),
            segment(2_899, 3_000, "another unreliable timestamp"),
        ];
        retain_window_segments(&mut chunk, STEP_SAMPLES, STEP_SAMPLES * 2);
        append_chunk(&mut segments, chunk, STEP_SAMPLES);
        assert_eq!(segments, vec![previous, segment(3_000, 3_400, "model.")]);
    }

    #[test]
    fn next_window_owns_cues_starting_in_the_trailing_overlap() {
        let mut chunk = vec![
            segment(2_400, 2_912, "how to use its tools."),
            segment(2_964, 3_000, "tools,"),
        ];
        retain_window_segments(&mut chunk, 0, STEP_SAMPLES);
        let mut segments = Vec::new();
        append_chunk(&mut segments, chunk, 0);
        append_chunk(
            &mut segments,
            vec![segment(2_900, 3_500, "tools and the prompt are the core.")],
            STEP_SAMPLES,
        );
        assert_eq!(
            segments,
            vec![
                segment(2_400, 2_912, "how to use its tools."),
                segment(2_912, 3_500, "and the prompt are the core."),
            ]
        );
    }

    #[test]
    fn keeps_final_window_cues_through_eof_but_not_beyond_it() {
        let mut segments = vec![
            segment(2_900, 2_950, "last words"),
            segment(2_950, 3_000, "more words"),
            segment(3_000, 3_100, "beyond the audio"),
        ];
        retain_window_segments(&mut segments, 0, CHUNK_SAMPLES);
        assert_eq!(
            segments,
            vec![
                segment(2_900, 2_950, "last words"),
                segment(2_950, 3_000, "more words"),
            ]
        );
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
