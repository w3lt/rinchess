//! What a file says about its agent, and whether this engine can play it.

use crate::tensors;
use rinchess_rl::encode::{CONTRACT_VERSION, MAX_HISTORY};
use serde::Deserialize;

/// The key of the metadata in an ONNX file.
pub(crate) const KEY: &str = "rinchess";
const FORMAT: &str = "rinchess-onnx-agent";
const VERSION: u64 = 1;

/// Which agent a file contains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct About {
    /// The name in its population, like `alpha1`.
    pub agent: String,
    /// The name of its variant, like `free`.
    pub design: String,
    /// The run that trained it.
    pub run: String,
    /// Completed generations.
    pub completed: u32,
    /// Updates of its network.
    pub updates: u64,
    /// The hash of its weights, as in the evaluations of the run.
    pub weights: String,
    /// How many positions it sees, including the current one.
    pub history: usize,
}

/// The first part of the metadata, which all versions have.
#[derive(Deserialize)]
struct Head {
    format: String,
    version: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    #[serde(rename = "format")]
    _format: String,
    #[serde(rename = "version")]
    _version: u64,
    contract: u32,
    inputs: Vec<(String, String)>,
    history: usize,
    perspective: String,
    draw_policy: String,
    agent: String,
    design: String,
    run: String,
    completed: u32,
    updates: u64,
    weights: String,
}

impl About {
    /// Reads the metadata. Everything must be known, because an agent that gets
    /// other numbers than in its training would still play, but badly.
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let bad = |error: serde_json::Error| format!("its metadata cannot be read: {error}");
        let head: Head = serde_json::from_str(text).map_err(bad)?;
        if head.format != FORMAT || head.version != VERSION {
            return Err(format!(
                "its format is {} {}, and this engine reads {FORMAT} {VERSION}",
                head.format, head.version
            ));
        }
        let found: Document = serde_json::from_str(text).map_err(bad)?;
        if found.contract != CONTRACT_VERSION {
            return Err(format!(
                "it was trained with version {} of the tensor contract, and this engine has {}",
                found.contract, CONTRACT_VERSION
            ));
        }
        if !(1..=MAX_HISTORY).contains(&found.history) {
            return Err(format!("it cannot see {} positions", found.history));
        }
        if found.perspective != "actor" || found.draw_policy != "auto" {
            return Err(format!(
                "it was trained with perspective {:?} and draw policy {:?}, not \"actor\" and \
                 \"auto\"",
                found.perspective, found.draw_policy
            ));
        }
        let expected = tensors::inputs(found.history);
        let is_known = expected.len() == found.inputs.len()
            && expected
                .iter()
                .zip(&found.inputs)
                .all(|(one, (name, kind))| (&one.name, &one.kind) == (name, kind));
        if !is_known {
            return Err("it needs other inputs than this engine computes".to_owned());
        }
        for text in [&found.agent, &found.design, &found.run] {
            // They become parts of lines of the protocol.
            if text.trim().is_empty() || text.chars().any(char::is_control) {
                return Err(format!("{text:?} is no name"));
            }
        }
        Ok(Self {
            agent: found.agent,
            design: found.design,
            run: found.run,
            completed: found.completed,
            updates: found.updates,
            weights: found.weights,
            history: found.history,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn document() -> Value {
        let inputs: Vec<_> = tensors::inputs(8)
            .into_iter()
            .map(|one| (one.name, one.kind))
            .collect();
        json!({
            "format": FORMAT, "version": VERSION, "contract": CONTRACT_VERSION,
            "inputs": inputs, "history": 8, "perspective": "actor", "draw_policy": "auto",
            "agent": "alpha1", "design": "free", "run": "first", "completed": 50,
            "updates": 7, "weights": "00",
        })
    }

    #[test]
    fn the_known_format_is_read() {
        let about = About::parse(&document().to_string()).unwrap();
        assert_eq!((about.agent.as_str(), about.completed), ("alpha1", 50));
        assert_eq!((about.run.as_str(), about.history), ("first", 8));
    }

    #[test]
    fn everything_unknown_is_refused() {
        for (name, value, reason) in [
            ("format", json!("other"), "its format is other 1"),
            ("version", json!(2), "its format is rinchess-onnx-agent 2"),
            ("contract", json!(99), "version 99 of the tensor contract"),
            ("history", json!(9), "9 positions"),
            ("history", json!(0), "0 positions"),
            ("perspective", json!("absolute"), "perspective \"absolute\""),
            ("draw_policy", json!("explicit"), "draw policy \"explicit\""),
            ("inputs", json!([["pieces", "uint8"]]), "other inputs"),
            ("agent", json!("a\nbestmove e2e4"), "is no name"),
            ("run", json!(" "), "is no name"),
            ("completed", json!(-1), "cannot be read"),
            ("surprise", json!(1), "unknown field"),
        ] {
            let mut changed = document();
            changed[name] = value;
            let error = About::parse(&changed.to_string()).unwrap_err();
            assert!(error.contains(reason), "{name}: {error}");
        }
        let mut missing = document();
        missing.as_object_mut().unwrap().remove("weights");
        let error = About::parse(&missing.to_string()).unwrap_err();
        assert!(error.contains("missing field"), "{error}");
        assert!(About::parse("no JSON").is_err());
        let mut newer = document();
        newer["version"] = json!(2);
        newer["surprise"] = json!(1);
        let error = About::parse(&newer.to_string()).unwrap_err();
        assert!(error.contains("this engine reads"), "{error}");
    }
}
