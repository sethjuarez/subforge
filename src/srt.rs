#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Segment {
    /// Whisper timestamps are expressed in centiseconds.
    pub start_centiseconds: i64,
    pub end_centiseconds: i64,
    pub text: String,
}

pub fn format_srt(segments: &[Segment]) -> String {
    let mut output = String::new();
    let mut previous_end = 0_i64;
    let mut number = 1_usize;

    for segment in segments {
        let text = normalize_text(&segment.text);
        if text.is_empty() {
            continue;
        }

        let start = segment.start_centiseconds.max(previous_end).max(0);
        let end = segment.end_centiseconds.max(start + 1);

        output.push_str(&number.to_string());
        output.push('\n');
        output.push_str(&format_timestamp(start));
        output.push_str(" --> ");
        output.push_str(&format_timestamp(end));
        output.push('\n');
        output.push_str(&text);
        output.push_str("\n\n");

        previous_end = end;
        number += 1;
    }

    output
}

pub fn format_timestamp(centiseconds: i64) -> String {
    let milliseconds = centiseconds.max(0).saturating_mul(10);
    let hours = milliseconds / 3_600_000;
    let minutes = (milliseconds % 3_600_000) / 60_000;
    let seconds = (milliseconds % 60_000) / 1_000;
    let milliseconds = milliseconds % 1_000;

    format!("{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}")
}

fn normalize_text(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::{Segment, format_srt, format_timestamp};

    #[test]
    fn formats_srt_timestamps_including_hours() {
        assert_eq!(format_timestamp(0), "00:00:00,000");
        assert_eq!(format_timestamp(372_345), "01:02:03,450");
    }

    #[test]
    fn formats_ordered_valid_cues() {
        let srt = format_srt(&[
            Segment {
                start_centiseconds: 0,
                end_centiseconds: 120,
                text: " First cue ".into(),
            },
            Segment {
                start_centiseconds: 100,
                end_centiseconds: 100,
                text: "Second\n\ncue".into(),
            },
            Segment {
                start_centiseconds: 200,
                end_centiseconds: 220,
                text: "   ".into(),
            },
        ]);

        assert_eq!(
            srt,
            "1\n00:00:00,000 --> 00:00:01,200\nFirst cue\n\n2\n00:00:01,200 --> 00:00:01,210\nSecond\ncue\n\n"
        );
    }
}
