//! Machine-readable output.

use crate::measure::Record;
use crate::system::Metadata;
use std::fmt::Write;

/// A value in a result file.
enum Value {
    Text(String),
    Number(u64),
    Signed(i64),
    /// A ratio with four decimals.
    Ratio(f64),
    Flag(bool),
}

fn ratio(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

/// Returns all columns of a record, in the order they are written.
fn columns(record: &Record<'_>) -> Vec<(&'static str, Value)> {
    use Value::{Flag, Number, Ratio, Signed, Text};
    let result = &record.result;
    let stats = &result.stats;
    let table = &stats.table;
    vec![
        ("position", Text(record.position.id.clone())),
        ("category", Text(record.position.category.clone())),
        ("fen", Text(record.position.fen.clone())),
        ("variant", Text(record.variant.label.clone())),
        ("config", Text(record.variant.config.to_string())),
        ("evaluator", Text(record.evaluator.clone())),
        ("budget", Text(record.budget.to_string())),
        ("warm", Flag(record.warm)),
        ("repetition", Number(record.repetition.into())),
        ("best_move", Text(record.decision())),
        // Centipawns, or ±(31000 - plies) for a mate.
        ("score", Signed(result.score.raw().into())),
        ("pv", Text(result.principal_variation.to_string())),
        ("completed_depth", Number(result.completed_depth.into())),
        ("selective_depth", Number(stats.selective_depth.into())),
        ("termination", Text(format!("{:?}", result.termination))),
        ("nodes", Number(stats.nodes)),
        ("quiescence_nodes", Number(stats.quiescence_nodes)),
        ("total_nodes", Number(stats.total_nodes())),
        ("elapsed_us", Number(result.elapsed.as_micros() as u64)),
        ("nps", Number(result.nodes_per_second())),
        ("cutoffs", Number(stats.cutoffs)),
        ("first_move_cutoffs", Number(stats.first_move_cutoffs)),
        ("quiescence_cutoffs", Number(stats.quiescence_cutoffs)),
        ("pvs_researches", Number(stats.pvs_researches)),
        ("aspiration_researches", Number(stats.aspiration_researches)),
        ("tt_probes", Number(table.probes)),
        ("tt_hits", Number(table.hits)),
        ("tt_usable_hits", Number(table.usable_hits)),
        ("tt_cutoffs", Number(table.cutoffs)),
        ("tt_stores", Number(table.stores)),
        ("tt_replacements", Number(table.replacements)),
        ("tt_hit_rate", Ratio(ratio(table.hits, table.probes))),
        ("tt_cutoff_rate", Ratio(ratio(table.cutoffs, table.probes))),
        ("hash_permille", Number(result.hash_permille.into())),
    ]
}

/// Writes a JSON object with the metadata and one object per search.
pub(crate) fn json(metadata: &Metadata, records: &[Record<'_>]) -> String {
    let mut out = String::from("{\n  \"metadata\": {");
    for (index, (key, value)) in metadata.entries.iter().enumerate() {
        let comma = if index == 0 { "" } else { "," };
        let _ = write!(out, "{comma}\n    {}: {}", quote(key), quote(value));
    }
    out += "\n  },\n  \"records\": [";
    for (index, record) in records.iter().enumerate() {
        out += if index == 0 { "\n    {" } else { ",\n    {" };
        for (index, (key, value)) in columns(record).into_iter().enumerate() {
            let comma = if index == 0 { "" } else { ", " };
            let _ = write!(out, "{comma}{}: ", quote(key));
            let _ = match value {
                Value::Text(text) => write!(out, "{}", quote(&text)),
                Value::Number(number) => write!(out, "{number}"),
                Value::Signed(number) => write!(out, "{number}"),
                Value::Ratio(ratio) => write!(out, "{ratio:.4}"),
                Value::Flag(flag) => write!(out, "{flag}"),
            };
        }
        out.push('}');
    }
    out += "\n  ]\n}\n";
    out
}

/// Writes the metadata as comment lines followed by a table with a header.
pub(crate) fn csv(metadata: &Metadata, records: &[Record<'_>]) -> String {
    let mut out = String::new();
    for (key, value) in &metadata.entries {
        let _ = writeln!(out, "# {key}: {value}");
    }
    for (index, record) in records.iter().enumerate() {
        let columns = columns(record);
        if index == 0 {
            let header: Vec<_> = columns.iter().map(|(key, _)| *key).collect();
            let _ = writeln!(out, "{}", header.join(","));
        }
        let cells: Vec<_> = columns
            .into_iter()
            .map(|(_, value)| match value {
                Value::Text(text) => field(text),
                Value::Number(number) => number.to_string(),
                Value::Signed(number) => number.to_string(),
                Value::Ratio(ratio) => format!("{ratio:.4}"),
                Value::Flag(flag) => flag.to_string(),
            })
            .collect();
        let _ = writeln!(out, "{}", cells.join(","));
    }
    out
}

/// Quotes a CSV field if necessary (RFC 4180). Labels are free text.
fn field(text: String) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text
    }
}

/// Formats a JSON string.
fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out += "\\\"",
            '\\' => out += "\\\\",
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_strings_are_escaped() {
        assert_eq!(quote("a\"b\\c\nd é"), "\"a\\\"b\\\\c\\u000ad é\"");
    }

    #[test]
    fn csv_fields_are_quoted_if_necessary() {
        for (text, expected) in [
            ("plain text", "plain text"),
            ("a,b", "\"a,b\""),
            ("the \"best\"", "\"the \"\"best\"\"\""),
        ] {
            assert_eq!(field(text.to_owned()), expected);
        }
    }

    #[test]
    fn rates_of_nothing_are_zero() {
        assert_eq!(ratio(0, 0), 0.0);
        assert_eq!(ratio(1, 4), 0.25);
    }
}
