use std::path::PathBuf;

use hoot_polars::{DecodeOptions, HootParser, HootReader, SignalStats, TailPolicy};

#[test]
#[ignore = "requires a maintainer-authorized HOOT_TEST_INPUT"]
fn authorized_external_input_is_readable() -> Result<(), Box<dyn std::error::Error>> {
    let Some(path) = std::env::var_os("HOOT_TEST_INPUT").map(PathBuf::from) else {
        eprintln!("skipped: HOOT_TEST_INPUT is not set");
        return Ok(());
    };
    if !path.is_file() {
        return Err(format!("HOOT_TEST_INPUT is not a file: {}", path.display()).into());
    }

    let bytes = std::fs::read(&path)?;
    let report = HootParser::inspect(&bytes)?;
    if report.raw_frames == 0 {
        return Err("input contains no physical records".into());
    }

    // Schema-pass statistics must equal a full update traversal.
    let reader = HootReader::with_options(
        &bytes,
        DecodeOptions {
            tail_policy: TailPolicy::Lenient,
            ..DecodeOptions::default()
        },
    )?;
    let mut traversed = std::collections::BTreeMap::<u32, SignalStats>::new();
    for update in reader.updates(&report.schema) {
        let update = update?;
        let entry = traversed.entry(update.raw_id).or_insert(SignalStats {
            count: 0,
            first_timestamp_us: update.timestamp_us,
            last_timestamp_us: update.timestamp_us,
        });
        entry.count += 1;
        entry.first_timestamp_us = entry.first_timestamp_us.min(update.timestamp_us);
        entry.last_timestamp_us = entry.last_timestamp_us.max(update.timestamp_us);
    }
    if traversed != report.signal_stats {
        let differing = report
            .signal_stats
            .keys()
            .chain(traversed.keys())
            .filter(|id| report.signal_stats.get(id) != traversed.get(id))
            .count();
        return Err(format!("signal_stats differ from traversal for {differing} signals").into());
    }

    eprintln!(
        "decoded {} physical records and {} signal definitions; stats verified for {} signals",
        report.raw_frames,
        report.schema.len(),
        report.signal_stats.len()
    );
    Ok(())
}
