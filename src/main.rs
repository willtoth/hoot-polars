use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use hoot_polars::{
    DecodeOptions, HootError, HootParser, HootReader, Result, TailPolicy, canonicalize_tail,
};
use memmap2::Mmap;
use polars::io::parquet::write::{BatchedWriter, ParquetCompression, ParquetWriter};
use polars::prelude::{CompatLevel, DataFrame, PolarsError, PolarsResult};
use polars_parquet::write::{CompressedPage, array_to_columns, compress, get_dtype_encoding};

#[derive(Debug, Parser)]
#[command(version, about = "Native CTRE Phoenix 6 HOOT decoder")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Inspect the file header, framing, and unsupported physical records.
    Info {
        input: PathBuf,
        #[arg(long, value_enum, default_value_t = TailMode::Lenient)]
        tail: TailMode,
        /// Emit one machine-readable JSON object.
        #[arg(long)]
        json: bool,
        /// Count native semantic updates and unique sparse-row timestamps.
        #[arg(long)]
        semantic_stats: bool,
    },
    /// Print the metadata-bearing native signal schema as JSON.
    Schema {
        input: PathBuf,
        #[arg(long, value_enum, default_value_t = TailMode::Lenient)]
        tail: TailMode,
    },
    /// Convert supported native signals to a sparse Parquet table.
    Convert {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 50_000)]
        rows_per_batch: usize,
        /// Rows per Parquet row group, independent of decoder batch size.
        #[arg(long, default_value_t = 50_000)]
        row_group_rows: usize,
        /// Overlap decoding and Parquet writing using one queued decoder batch.
        #[arg(long)]
        pipeline: bool,
        /// Write one wide file or a directory of device-grouped tables.
        #[arg(long, value_enum, default_value_t = Layout::Wide)]
        layout: Layout,
        /// Export only these exact signal names (repeat for multiple signals).
        #[arg(long = "signal")]
        signals: Vec<String>,
        #[arg(long, value_enum, default_value_t = TailMode::Lenient)]
        tail: TailMode,
        /// Minimum timestamp disorder retained before emitting ordered rows.
        /// Conversion widens this to the regression measured in the input.
        #[arg(long, default_value_t = 5_000_000)]
        reorder_window_us: i64,
        /// Hard ceiling for unique timestamp rows in the reorder buffer.
        #[arg(long, default_value_t = 100_000)]
        max_buffered_rows: usize,
        #[arg(long, value_enum, default_value_t = Compression::Zstd)]
        compression: Compression,
    },
    /// Write a strict derived copy by discarding an incomplete final record.
    RepairTail { input: PathBuf, output: PathBuf },
    /// Inspect exact physical records for one arbitration ID.
    Frames {
        input: PathBuf,
        /// Arbitration ID in decimal or with a 0x prefix.
        #[arg(long, value_parser = parse_u32)]
        arbitration_id: u32,
        /// Restrict to one record class.
        #[arg(long)]
        record_class: Option<u8>,
        /// Maximum distinct payload variants to print.
        #[arg(long, default_value_t = 32)]
        limit: usize,
        #[arg(long, value_enum, default_value_t = TailMode::Lenient)]
        tail: TailMode,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TailMode {
    Strict,
    Lenient,
}

impl From<TailMode> for DecodeOptions {
    fn from(value: TailMode) -> Self {
        Self {
            tail_policy: match value {
                TailMode::Strict => TailPolicy::Strict,
                TailMode::Lenient => TailPolicy::Lenient,
            },
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Compression {
    Uncompressed,
    Snappy,
    Gzip,
    Brotli,
    Zstd,
    Lz4Raw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Layout {
    Wide,
    Grouped,
}

impl From<Compression> for ParquetCompression {
    fn from(value: Compression) -> Self {
        match value {
            Compression::Uncompressed => Self::Uncompressed,
            Compression::Snappy => Self::Snappy,
            Compression::Gzip => Self::Gzip(None),
            Compression::Brotli => Self::Brotli(None),
            Compression::Zstd => Self::Zstd(None),
            Compression::Lz4Raw => Self::Lz4Raw,
        }
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    match Args::parse().command {
        Command::Info {
            input,
            tail,
            json,
            semantic_stats,
        } => info(&input, tail.into(), json, semantic_stats),
        Command::Schema { input, tail } => schema(&input, tail.into()),
        Command::Convert {
            input,
            output,
            rows_per_batch,
            row_group_rows,
            pipeline,
            layout,
            signals,
            tail,
            reorder_window_us,
            max_buffered_rows,
            compression,
        } => {
            let mut options: DecodeOptions = tail.into();
            options.reorder_window_us = reorder_window_us;
            options.max_buffered_rows = max_buffered_rows;
            convert(
                &input,
                &output,
                rows_per_batch,
                row_group_rows,
                &signals,
                options,
                ExportOptions {
                    compression: compression.into(),
                    pipeline,
                    layout,
                },
            )
        }
        Command::RepairTail { input, output } => repair_tail(&input, &output),
        Command::Frames {
            input,
            arbitration_id,
            record_class,
            limit,
            tail,
        } => frames(&input, tail.into(), arbitration_id, record_class, limit),
    }
}

fn parse_u32(value: &str) -> std::result::Result<u32, String> {
    let value = value.trim();
    if let Some(hex) = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16).map_err(|error| error.to_string())
    } else {
        value.parse::<u32>().map_err(|error| error.to_string())
    }
}

fn map_file(path: &Path) -> Result<(File, Mmap)> {
    let file = File::open(path)?;
    // SAFETY: the returned mapping is read-only. The tuple keeps the file
    // alive, and callers finish all borrows before either value is dropped.
    let mmap = unsafe { Mmap::map(&file)? };
    Ok((file, mmap))
}

fn info(
    input: &Path,
    options: DecodeOptions,
    json: bool,
    include_semantic_stats: bool,
) -> Result<()> {
    let (_file, mmap) = map_file(input)?;
    let reader = HootReader::with_options(&mmap, options)?;
    let report = reader.infer_schema()?;
    let semantic_stats = if include_semantic_stats {
        let mut updates = 0_u64;
        let mut rows = BTreeSet::new();
        let mut signals = BTreeSet::new();
        for update in reader.updates(&report.schema) {
            let update = update?;
            updates += 1;
            rows.insert(update.timestamp_us);
            signals.insert(update.raw_id);
        }
        Some((updates, rows.len(), signals.len()))
    } else {
        None
    };
    if json {
        let value = serde_json::json!({
            "path": input,
            "size": mmap.len(),
            "header": reader.header(),
            "report": report,
            "semantic_stats": semantic_stats.map(|(updates, rows, signals)| serde_json::json!({
                "updates": updates,
                "unique_sparse_rows": rows,
                "signals_with_updates": signals,
            })),
        });
        println!("{}", serde_json::to_string_pretty(&value)?);
    } else {
        println!("path: {}", input.display());
        println!("size: {} bytes", mmap.len());
        println!("source: {}", reader.header().source);
        println!("compliancy: {}", reader.header().compliancy);
        println!(
            "start Unix seconds: {}",
            reader.header().start_time_unix_seconds
        );
        println!("physical frames: {}", report.raw_frames);
        println!("custom frames: {}", report.custom_frames);
        println!(
            "timestamp range: {:?}..{:?} us",
            report.min_timestamp_us, report.max_timestamp_us
        );
        println!(
            "out-of-order frames: {} (maximum regression {} us)",
            report.out_of_order_frames, report.max_out_of_order_us
        );
        println!("supported columns: {}", report.schema.len());
        if let Some((updates, rows, signals)) = semantic_stats {
            println!("semantic updates: {updates}");
            println!("unique sparse rows: {rows}");
            println!("signals with updates: {signals}");
        }
        println!(
            "unsupported physical frame variants: {}",
            report.unsupported_frames.len()
        );
        for unsupported in &report.unsupported_frames {
            println!(
                "  id=0x{:08x} class={} bytes={} count={} first_decoded={} first_compressed={}",
                unsupported.arbitration_id,
                unsupported.record_class,
                unsupported.payload_len,
                unsupported.count,
                unsupported.first_decoded_offset,
                unsupported.first_compressed_byte_offset
            );
        }
        if let Some(recovery) = &report.recovered_tail {
            println!(
                "lenient tail recovery: decoded={} compressed={} available={} needed={} missing_marker={} partial_code_bits={}",
                recovery.decoded_offset,
                recovery.compressed_byte_offset,
                recovery.decoded_bytes_available,
                recovery.decoded_bytes_needed,
                recovery.missing_end_marker,
                recovery.partial_code_bits
            );
            println!(
                "repair boundary: compressed byte {} bit {} (body bit {})",
                recovery.compressed_byte_offset,
                recovery.compressed_bit,
                recovery.discard_from_body_bit
            );
        }
    }
    Ok(())
}

fn repair_tail(input: &Path, output: &Path) -> Result<()> {
    if input == output
        || (output.exists()
            && input
                .canonicalize()
                .ok()
                .zip(output.canonicalize().ok())
                .is_some_and(|(input, output)| input == output))
    {
        return Err(HootError::InvalidArgument(
            "repair output must differ from the input; originals are never overwritten".to_owned(),
        ));
    }
    if output.exists() {
        return Err(HootError::InvalidArgument(format!(
            "repair output already exists: {}",
            output.display()
        )));
    }

    let (_file, mmap) = map_file(input)?;
    let repaired = canonicalize_tail(&mmap)?;
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    temporary.write_all(&repaired.bytes)?;
    temporary.as_file().sync_all()?;
    temporary
        .persist(output)
        .map_err(|error| std::io::Error::new(error.error.kind(), error.to_string()))?;
    println!(
        "wrote {} strict frames to {} ({} -> {} bytes, changed={})",
        repaired.report.retained_frames,
        output.display(),
        repaired.report.original_bytes,
        repaired.report.repaired_bytes,
        repaired.report.changed
    );
    Ok(())
}

fn frames(
    input: &Path,
    options: DecodeOptions,
    arbitration_id: u32,
    record_class: Option<u8>,
    limit: usize,
) -> Result<()> {
    let (_file, mmap) = map_file(input)?;
    let reader = HootReader::with_options(&mmap, options)?;
    let mut variants = BTreeMap::<(u8, Vec<u8>), (u64, i64, u64, u64, Vec<u8>)>::new();
    let mut total = 0_u64;
    for frame in reader.frames() {
        let frame = frame?;
        if frame.arbitration_id != arbitration_id
            || record_class.is_some_and(|class| frame.record_class != class)
        {
            continue;
        }
        total += 1;
        let entry = variants
            .entry((frame.record_class, frame.payload.clone()))
            .or_insert_with(|| {
                (
                    0,
                    frame.timestamp_us,
                    frame.decoded_offset,
                    frame.compressed_byte_offset,
                    frame.payload_delta.clone(),
                )
            });
        entry.0 += 1;
    }
    println!("arbitration ID: 0x{arbitration_id:08x}");
    println!("matching frames: {total}");
    println!("distinct class/payload variants: {}", variants.len());
    for ((class, payload), (count, timestamp, decoded, compressed, delta)) in
        variants.into_iter().take(limit)
    {
        println!(
            "class={class} bytes={} count={count} first_timestamp={timestamp} first_decoded={decoded} first_compressed={compressed} payload={} first_delta={}",
            payload.len(),
            hex::encode(payload),
            hex::encode(delta),
        );
    }
    Ok(())
}

fn schema(input: &Path, options: DecodeOptions) -> Result<()> {
    let (_file, mmap) = map_file(input)?;
    let reader = HootReader::with_options(&mmap, options)?;
    println!("{}", serde_json::to_string_pretty(&reader.infer_schema()?)?);
    Ok(())
}

struct ExportOptions {
    compression: ParquetCompression,
    pipeline: bool,
    layout: Layout,
}

impl From<ParquetCompression> for ExportOptions {
    fn from(compression: ParquetCompression) -> Self {
        Self {
            compression,
            pipeline: false,
            layout: Layout::Wide,
        }
    }
}

fn convert(
    input: &Path,
    output: &Path,
    rows_per_batch: usize,
    row_group_rows: usize,
    signals: &[String],
    options: DecodeOptions,
    export: ExportOptions,
) -> Result<()> {
    if rows_per_batch == 0 || row_group_rows == 0 {
        return Err(HootError::InvalidArgument(
            "batch and row-group sizes must be greater than zero".to_owned(),
        ));
    }
    if export.layout == Layout::Grouped && (export.pipeline || !signals.is_empty()) {
        return Err(HootError::InvalidArgument(
            "--layout grouped cannot be combined with --pipeline or --signal".to_owned(),
        ));
    }
    let prepared = HootParser::prepare_file_with_options(input, options)?;
    if export.layout == Layout::Grouped {
        return convert_grouped(
            &prepared,
            output,
            rows_per_batch,
            row_group_rows,
            export.compression,
        );
    }
    let names = signals.iter().map(String::as_str).collect::<Vec<_>>();
    let projection = if signals.is_empty() {
        prepared.select_all()?
    } else {
        prepared.select(&names)?
    };
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    let temporary = tempfile::NamedTempFile::new_in(parent)?;
    let writer = ParquetWriter::new(BufWriter::with_capacity(
        1024 * 1024,
        temporary.as_file().try_clone()?,
    ))
    .with_compression(export.compression)
    .batched(projection.schema())?;
    let output_groups = ParquetGroups {
        writer,
        pending: None,
        row_group_rows,
    };
    let mut rows = 0;
    write_batches(output_groups, export.pipeline, |on_batch| {
        projection.process_batched(rows_per_batch, |batch| {
            rows += batch.height();
            on_batch(batch)
        })?;
        Ok(())
    })?;
    temporary
        .persist(output)
        .map_err(|error| std::io::Error::new(error.error.kind(), error.to_string()))?;
    println!(
        "wrote {} rows and {} columns to {}",
        rows,
        projection.schema().len(),
        output.display()
    );
    Ok(())
}

fn convert_grouped(
    prepared: &hoot_polars::PreparedHoot,
    output: &Path,
    rows_per_batch: usize,
    row_group_rows: usize,
    compression: ParquetCompression,
) -> Result<()> {
    // Check before doing expensive work; create_dir below is the authoritative
    // no-clobber reservation, including races with another process.
    match std::fs::symlink_metadata(output) {
        Ok(_) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "grouped output already exists",
            )
            .into());
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staging = tempfile::tempdir_in(parent)?;
    // Stable schema order gives short filenames independent of batch size;
    // input-derived group names are metadata only, never filesystem paths.
    let filenames = prepared
        .report()
        .schema
        .signals()
        .map(|signal| {
            signal
                .device
                .as_ref()
                .map_or_else(|| "custom".to_owned(), |device| format!("device/{device}"))
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .enumerate()
        .map(|(index, group)| (group, format!("group-{index:06}.parquet")))
        .collect::<BTreeMap<_, _>>();
    let mut writers = BTreeMap::<String, ParquetGroups<BufWriter<File>>>::new();
    let mut manifest_groups = BTreeMap::new();
    let mut rows = 0;
    prepared.process_narrow_batched(rows_per_batch, |batch| {
        rows += batch.frame.height();
        let groups = match writers.entry(batch.group.clone()) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                let filename = filenames.get(&batch.group).ok_or_else(|| {
                    HootError::Schema("unexpected narrow output group".to_owned())
                })?;
                let file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(staging.path().join(filename))?;
                let writer = ParquetWriter::new(BufWriter::with_capacity(1024 * 1024, file))
                    .with_compression(compression)
                    .batched(batch.frame.schema())?;
                manifest_groups.insert(batch.group, filename.clone());
                entry.insert(ParquetGroups {
                    writer,
                    pending: None,
                    row_group_rows,
                })
            }
        };
        groups.push(batch.frame)
    })?;
    for groups in writers.into_values() {
        groups.finish()?;
    }
    let manifest = serde_json::json!({
        "format": "hoot-polars-grouped",
        "version": 1,
        "ordering": ["timestamp", "source_sequence"],
        "groups": manifest_groups,
    });
    let mut manifest_file = File::create(staging.path().join("manifest.json"))?;
    serde_json::to_writer_pretty(&mut manifest_file, &manifest)?;
    manifest_file.flush()?;
    drop(manifest_file);
    let mut files = manifest_groups.values().cloned().collect::<Vec<_>>();
    files.push("manifest.json".to_owned());
    publish_grouped(staging.path(), output, &files)?;
    println!(
        "wrote {rows} grouped rows in {} tables to {}",
        manifest_groups.len(),
        output.display()
    );
    Ok(())
}

// A manifest is the completion marker. Reserve a new directory and create each
// child exclusively; publish the manifest last. Never remove preexisting data.
fn publish_grouped(staging: &Path, output: &Path, files: &[String]) -> Result<()> {
    std::fs::create_dir(output)?;
    let mut created = Vec::new();
    let result: Result<()> = (|| {
        for filename in files {
            let destination = output.join(filename);
            if filename == "manifest.json" {
                // The final name appears only after a complete flushed copy.
                let mut target = tempfile::NamedTempFile::new_in(output)?;
                let mut source = File::open(staging.join(filename))?;
                std::io::copy(&mut source, target.as_file_mut())?;
                target.as_file_mut().flush()?;
                target
                    .persist_noclobber(&destination)
                    .map_err(|error| error.error)?;
                created.push(destination);
                continue;
            }
            let mut target = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&destination)?;
            created.push(destination);
            let mut source = File::open(staging.join(filename))?;
            std::io::copy(&mut source, &mut target)?;
            target.flush()?;
        }
        Ok(())
    })();
    if result.is_err() {
        for file in created.into_iter().rev() {
            let _ = std::fs::remove_file(file);
        }
        let _ = std::fs::remove_dir(output);
    }
    result
}

// Only the writer crosses the thread boundary. Decoding remains on the caller's
// thread, and the bounded FIFO preserves batch ordering and limits queued data.
fn write_batches<W, F>(mut groups: ParquetGroups<W>, pipeline: bool, produce: F) -> Result<()>
where
    W: Write + Send,
    F: FnOnce(&mut dyn FnMut(DataFrame) -> Result<()>) -> Result<()>,
{
    if !pipeline {
        produce(&mut |batch| groups.push(batch))?;
        return groups.finish();
    }
    std::thread::scope(|scope| {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        let writer = std::thread::Builder::new()
            .name("parquet-writer".to_owned())
            .spawn_scoped(scope, move || {
                for batch in receiver {
                    groups.push(batch)?;
                }
                // Polars finishes the footer and flushes its underlying writer.
                groups.finish()
            })?;
        let decoded = produce(&mut |batch| {
            sender.send(batch).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "Parquet writer stopped before receiving the next batch",
                )
                .into()
            })
        });
        // Disconnect even on decoder failure so the worker cannot wait forever.
        drop(sender);
        let written = writer
            .join()
            .map_err(|_| std::io::Error::other("Parquet writer thread panicked"))?;
        // Preserve a concrete writer/flush error instead of the secondary send
        // error. A decoder error also prevents the temporary file being saved.
        written?;
        decoded
    })
}

// Coalesce small decoder batches and split oversized batches so Parquet work
// scales with row groups, while retaining at most one unfinished output group.
struct ParquetGroups<W: Write> {
    writer: BatchedWriter<W>,
    pending: Option<DataFrame>,
    row_group_rows: usize,
}
impl<W: Write> ParquetGroups<W> {
    fn push(&mut self, batch: DataFrame) -> Result<()> {
        let mut offset = 0;
        while offset < batch.height() {
            let pending_rows = self.pending.as_ref().map_or(0, DataFrame::height);
            let take = (self.row_group_rows - pending_rows).min(batch.height() - offset);
            let part = batch.slice(offset as i64, take);
            if let Some(pending) = &mut self.pending {
                pending.vstack_mut(&part)?;
            } else {
                self.pending = Some(part);
            }
            offset += take;
            if pending_rows + take == self.row_group_rows {
                self.flush()?;
            }
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        if let Some(mut batch) = self.pending.take() {
            // BatchedWriter emits groups per aligned chunk; merge chunks first.
            batch.rechunk_mut();
            write_parquet_group(&mut self.writer, &batch)?;
        }
        Ok(())
    }
    fn finish(mut self) -> Result<()> {
        self.flush()?;
        self.writer.finish()?;
        Ok(())
    }
}

// Fully encode and compress each column before ordered output. The high-level
// writer's column iterators otherwise defer much of this work until serial I/O.
// Retain compressed pages for only the current row group, never the whole log.
fn write_parquet_group<W: Write>(writer: &mut BatchedWriter<W>, frame: &DataFrame) -> Result<()> {
    let (schema, fields, encodings, options) = {
        let file = writer
            .get_writer()
            .lock()
            .map_err(|_| std::io::Error::other("Parquet writer state was poisoned"))?;
        let schema = file.schema().clone();
        let encodings = schema
            .iter_values()
            .map(|field| get_dtype_encoding(&field.dtype))
            .collect::<Vec<_>>();
        (
            schema,
            file.parquet_schema().fields().to_vec(),
            encodings,
            file.options(),
        )
    };
    for chunk in frame.iter_chunks(CompatLevel::newest(), false) {
        if chunk.schema() != &schema || chunk.columns().len() != fields.len() {
            return Err(HootError::Schema(
                "Parquet row-group schema changed".to_owned(),
            ));
        }
        if chunk.is_empty() {
            continue;
        }
        let encode = |index: usize| -> PolarsResult<Vec<Vec<CompressedPage>>> {
            array_to_columns(
                &chunk.columns()[index],
                fields[index].clone(),
                options,
                &encodings[index],
            )?
            .into_iter()
            .map(|pages| {
                pages
                    .map(|page| {
                        compress(page?, Vec::new(), options.compression).map_err(PolarsError::from)
                    })
                    .collect()
            })
            .collect()
        };
        let mut results = std::iter::repeat_with(|| None)
            .take(fields.len())
            .collect::<Vec<_>>();
        let workers = polars_core::runtime::RAYON.current_num_threads();
        if workers <= 1 || fields.len() <= 1 {
            for (index, result) in results.iter_mut().enumerate() {
                *result = Some(encode(index));
            }
        } else {
            let chunk_size = fields.len().div_ceil(workers.saturating_mul(4));
            polars_core::runtime::RAYON.scope(|scope| {
                for (chunk_index, slots) in results.chunks_mut(chunk_size).enumerate() {
                    let encode = &encode;
                    scope.spawn(move |_| {
                        for (offset, slot) in slots.iter_mut().enumerate() {
                            *slot = Some(encode(chunk_index * chunk_size + offset));
                        }
                    });
                }
            });
        }
        // Flatten only after checking results in schema order, keeping the
        // chosen error and leaf-column ordering independent of scheduling.
        let mut pages = Vec::new();
        for result in results {
            pages.extend(result.ok_or_else(|| {
                HootError::Schema("Parquet column worker did not complete".to_owned())
            })??);
        }
        writer.write_row_group(chunk.len() as u64, &pages)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::io::parquet::read::ParquetReader;
    use polars::prelude::{NamedFrom, SerReader, Series};

    #[test]
    fn parquet_groups_split_coalesce_and_preserve_nulls() {
        let expected = DataFrame::new(
            7,
            vec![
                Series::new("timestamp".into(), (0_i64..7).collect::<Vec<_>>()).into(),
                Series::new(
                    "value".into(),
                    [Some(1_i64), None, Some(3), None, None, Some(6), Some(7)],
                )
                .into(),
            ],
        )
        .unwrap();
        for batch_size in [1, 2, 3, 5, 7] {
            let output = tempfile::NamedTempFile::new().unwrap();
            let writer = ParquetWriter::new(output.reopen().unwrap())
                .batched(expected.schema())
                .unwrap();
            let mut groups = ParquetGroups {
                writer,
                pending: None,
                row_group_rows: 3,
            };
            for offset in (0..7).step_by(batch_size) {
                groups
                    .push(expected.slice(offset as i64, batch_size.min(7 - offset)))
                    .unwrap();
            }
            groups.finish().unwrap();
            let mut reader = ParquetReader::new(output.reopen().unwrap());
            let metadata = reader.get_metadata().unwrap();
            assert_eq!(
                metadata
                    .row_groups
                    .iter()
                    .map(|group| group.num_rows())
                    .collect::<Vec<_>>(),
                vec![3, 3, 1]
            );
            assert!(reader.finish().unwrap().equals_missing(&expected));
        }
    }

    #[test]
    fn conversion_validates_projection_sizes_and_writes_empty_tables() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input.hoot");
        let output = dir.path().join("output.parquet");
        std::fs::write(
            &input,
            include_bytes!("../tests/fixtures/synthetic-two-double.hoot"),
        )
        .unwrap();
        let options: DecodeOptions = TailMode::Lenient.into();
        for (batch, group) in [(0, 2), (2, 0)] {
            assert!(
                convert(
                    &input,
                    &output,
                    batch,
                    group,
                    &[],
                    options,
                    ParquetCompression::Uncompressed.into()
                )
                .is_err()
            );
            assert!(!output.exists());
        }
        assert!(
            convert(
                &input,
                &output,
                1,
                2,
                &["absent".to_owned()],
                options,
                ParquetCompression::Uncompressed.into()
            )
            .is_err()
        );
        assert!(!output.exists());
        convert(
            &input,
            &output,
            1,
            2,
            &["x".to_owned()],
            options,
            ParquetCompression::Uncompressed.into(),
        )
        .unwrap();
        let frame = ParquetReader::new(File::open(&output).unwrap())
            .finish()
            .unwrap();
        assert_eq!(frame.get_column_names(), ["timestamp", "x"]);
        assert_eq!(frame.height(), 2);
        let empty = DataFrame::new(
            0,
            vec![Series::new("timestamp".into(), Vec::<i64>::new()).into()],
        )
        .unwrap();
        let file = tempfile::NamedTempFile::new().unwrap();
        let writer = ParquetWriter::new(file.reopen().unwrap())
            .batched(empty.schema())
            .unwrap();
        ParquetGroups {
            writer,
            pending: None,
            row_group_rows: 3,
        }
        .finish()
        .unwrap();
        assert!(
            ParquetReader::new(file.reopen().unwrap())
                .finish()
                .unwrap()
                .equals_missing(&empty)
        );
    }
    #[test]
    fn buffered_parquet_finish_propagates_flush_failures() {
        struct FailingFlush;
        impl Write for FailingFlush {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::other("synthetic flush failure"))
            }
        }
        let frame =
            DataFrame::new(1, vec![Series::new("timestamp".into(), [1_i64]).into()]).unwrap();
        let writer = ParquetWriter::new(BufWriter::with_capacity(1024, FailingFlush))
            .batched(frame.schema())
            .unwrap();
        let mut groups = ParquetGroups {
            writer,
            pending: None,
            row_group_rows: 3,
        };
        groups.push(frame).unwrap();
        assert!(groups.finish().is_err());
    }

    #[test]
    fn pipeline_matches_synchronous_conversion_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input.hoot");
        std::fs::write(
            &input,
            include_bytes!("../tests/fixtures/synthetic-two-double.hoot"),
        )
        .unwrap();
        let mut outputs = Vec::new();
        for pipeline in [false, true] {
            let output = dir.path().join(format!("output-{pipeline}.parquet"));
            convert(
                &input,
                &output,
                1,
                2,
                &["x".to_owned()],
                TailMode::Lenient.into(),
                ExportOptions {
                    compression: ParquetCompression::Uncompressed,
                    pipeline,
                    layout: Layout::Wide,
                },
            )
            .unwrap();
            outputs.push(std::fs::read(output).unwrap());
        }
        assert_eq!(outputs[0], outputs[1]);
    }

    #[test]
    fn pipeline_preserves_decoder_errors_and_finishes_empty_streams() {
        let frame = DataFrame::new(
            0,
            vec![Series::new("timestamp".into(), Vec::<i64>::new()).into()],
        )
        .unwrap();
        for fail in [false, true] {
            let mut output = Vec::new();
            let groups = ParquetGroups {
                writer: ParquetWriter::new(&mut output)
                    .batched(frame.schema())
                    .unwrap(),
                pending: None,
                row_group_rows: 3,
            };
            let result = write_batches(groups, true, |_| {
                if fail {
                    Err(HootError::InvalidArgument(
                        "synthetic decoder failure".into(),
                    ))
                } else {
                    Ok(())
                }
            });
            if fail {
                assert!(
                    matches!(result, Err(HootError::InvalidArgument(message)) if message == "synthetic decoder failure")
                );
            } else {
                result.unwrap();
                assert!(
                    ParquetReader::new(std::io::Cursor::new(output))
                        .finish()
                        .unwrap()
                        .equals_missing(&frame)
                );
            }
        }
    }

    #[test]
    fn pipeline_propagates_writer_flush_and_panic_failures() {
        #[derive(Clone, Copy)]
        enum Failure {
            Write,
            Flush,
            Panic,
        }
        struct FailingWriter(Failure);
        impl Write for FailingWriter {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                match self.0 {
                    Failure::Write => Err(std::io::Error::other("synthetic write failure")),
                    Failure::Panic => panic!("synthetic writer panic"),
                    Failure::Flush => Ok(data.len()),
                }
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::other("synthetic flush failure"))
            }
        }
        let frame =
            DataFrame::new(1, vec![Series::new("timestamp".into(), [1_i64]).into()]).unwrap();
        for failure in [Failure::Write, Failure::Flush, Failure::Panic] {
            let groups = ParquetGroups {
                writer: ParquetWriter::new(FailingWriter(failure))
                    .batched(frame.schema())
                    .unwrap(),
                pending: None,
                row_group_rows: 1,
            };
            let error = write_batches(groups, true, |send| {
                // Exceed channel capacity so early writer failure must wake a
                // blocked sender and allow the worker to be joined.
                for _ in 0..8 {
                    send(frame.clone())?;
                }
                Ok(())
            })
            .unwrap_err();
            let expected = match failure {
                Failure::Write => "synthetic write failure",
                Failure::Flush => "synthetic flush failure",
                Failure::Panic => "Parquet writer thread panicked",
            };
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn grouped_conversion_preserves_narrow_values_and_does_not_clobber() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input.hoot");
        let output = dir.path().join("grouped");
        std::fs::write(
            &input,
            include_bytes!("../tests/fixtures/synthetic-two-double.hoot"),
        )
        .unwrap();
        let convert_once = || {
            convert(
                &input,
                &output,
                1,
                2,
                &[],
                TailMode::Lenient.into(),
                ExportOptions {
                    compression: ParquetCompression::Uncompressed,
                    pipeline: false,
                    layout: Layout::Grouped,
                },
            )
        };
        convert_once().unwrap();
        let manifest_bytes = std::fs::read(output.join("manifest.json")).unwrap();
        let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes).unwrap();
        assert_eq!(manifest["version"], 1);
        assert_eq!(manifest["groups"]["custom"], "group-000000.parquet");
        let actual = ParquetReader::new(File::open(output.join("group-000000.parquet")).unwrap())
            .finish()
            .unwrap();
        let prepared =
            HootParser::prepare_file_with_options(&input, TailMode::Lenient.into()).unwrap();
        let mut expected = None;
        prepared
            .process_narrow_batched(8, |batch| {
                assert_eq!(batch.group, "custom");
                expected = Some(batch.frame);
                Ok(())
            })
            .unwrap();
        assert!(actual.equals_missing(&expected.unwrap()));
        assert!(actual.column("source_sequence").is_ok());
        assert!(convert_once().is_err());
        assert_eq!(
            std::fs::read(output.join("manifest.json")).unwrap(),
            manifest_bytes
        );
        for (pipeline, signals) in [(true, vec![]), (false, vec!["x".to_owned()])] {
            let unused = dir.path().join("unused");
            assert!(
                convert(
                    &input,
                    &unused,
                    1,
                    2,
                    &signals,
                    TailMode::Lenient.into(),
                    ExportOptions {
                        compression: ParquetCompression::Uncompressed,
                        pipeline,
                        layout: Layout::Grouped,
                    }
                )
                .is_err()
            );
            assert!(!unused.exists());
        }
    }

    #[test]
    fn grouped_publication_cleans_partial_output_and_preserves_existing_paths() {
        let dir = tempfile::tempdir().unwrap();
        let staging = dir.path().join("staging");
        let output = dir.path().join("output");
        std::fs::create_dir(&staging).unwrap();
        std::fs::write(staging.join("first.parquet"), b"synthetic").unwrap();
        assert!(
            publish_grouped(
                &staging,
                &output,
                &["first.parquet".to_owned(), "manifest.json".to_owned()]
            )
            .is_err()
        );
        assert!(!output.exists());
        std::fs::create_dir(&output).unwrap();
        assert!(publish_grouped(&staging, &output, &[]).is_err());
        assert!(output.is_dir());
        std::fs::remove_dir(&output).unwrap();
        std::fs::write(&output, b"keep").unwrap();
        assert!(publish_grouped(&staging, &output, &[]).is_err());
        assert_eq!(std::fs::read(output).unwrap(), b"keep");
    }

    #[test]
    fn grouped_publication_finishes_manifest_and_removes_temporary_names() {
        let dir = tempfile::tempdir().unwrap();
        let staging = dir.path().join("staging");
        let output = dir.path().join("output");
        std::fs::create_dir(&staging).unwrap();
        let bytes = br#"{"version":1,"groups":{}}"#;
        std::fs::write(staging.join("manifest.json"), bytes).unwrap();
        publish_grouped(&staging, &output, &["manifest.json".to_owned()]).unwrap();
        assert_eq!(std::fs::read(output.join("manifest.json")).unwrap(), bytes);
        assert_eq!(std::fs::read_dir(output).unwrap().count(), 1);
    }

    #[test]
    fn eager_parquet_matches_default_for_supported_column_types() {
        fn list(name: &str, values: Series) -> Series {
            Series::new(
                name.into(),
                vec![
                    Some(values.clone()),
                    None,
                    Some(values.slice(0, 0)),
                    Some(values),
                ],
            )
        }
        let mut frame = DataFrame::new(
            4,
            vec![
                Series::new("timestamp".into(), [1_i64, 2, 3, 4]).into(),
                Series::new("bool".into(), [Some(true), None, Some(false), Some(true)]).into(),
                Series::new("int".into(), [Some(-3_i64), None, Some(0), Some(7)]).into(),
                Series::new("float".into(), [Some(-1.5_f32), None, Some(0.0), Some(3.5)]).into(),
                Series::new(
                    "double".into(),
                    [Some(-1.5_f64), None, Some(0.0), Some(3.5)],
                )
                .into(),
                Series::new(
                    "string".into(),
                    [Some(""), None, Some("telemetry"), Some("µ")],
                )
                .into(),
                list("bools", Series::new("".into(), [true, false])).into(),
                list("ints", Series::new("".into(), [-1_i64, 3])).into(),
                list("floats", Series::new("".into(), [-1.0_f32, 3.0])).into(),
                list("doubles", Series::new("".into(), [-1.0_f64, 3.0])).into(),
                list("strings", Series::new("".into(), ["a", "b"])).into(),
            ],
        )
        .unwrap();
        frame.rechunk_mut();
        for compression in [
            ParquetCompression::Uncompressed,
            ParquetCompression::Zstd(None),
        ] {
            let mut baseline = Vec::new();
            let mut eager = Vec::new();
            let mut writer = ParquetWriter::new(&mut baseline)
                .with_compression(compression)
                .batched(frame.schema())
                .unwrap();
            writer.write_batch(&frame).unwrap();
            writer.finish().unwrap();
            drop(writer);
            let mut writer = ParquetWriter::new(&mut eager)
                .with_compression(compression)
                .batched(frame.schema())
                .unwrap();
            write_parquet_group(&mut writer, &frame).unwrap();
            writer.finish().unwrap();
            drop(writer);
            assert_eq!(baseline, eager);
            assert!(
                ParquetReader::new(std::io::Cursor::new(eager))
                    .finish()
                    .unwrap()
                    .equals_missing(&frame)
            );
        }
    }

    #[test]
    fn eager_parquet_rejects_changed_schema_before_encoding() {
        let expected =
            DataFrame::new(1, vec![Series::new("value".into(), [1_i64]).into()]).unwrap();
        let changed = DataFrame::new(1, vec![Series::new("value".into(), ["a"]).into()]).unwrap();
        let mut bytes = Vec::new();
        let mut writer = ParquetWriter::new(&mut bytes)
            .batched(expected.schema())
            .unwrap();
        assert!(matches!(
            write_parquet_group(&mut writer, &changed),
            Err(HootError::Schema(_))
        ));
    }
}
