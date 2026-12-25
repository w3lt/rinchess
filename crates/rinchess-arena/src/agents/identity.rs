//! What distinguishes one engine from another.

use super::uci::UciAgent;
use crate::agent::{AgentError, FailureKind};
use crate::config::{NativeConfig, RandomConfig, UciConfig};
use crate::digest::{sha256_file, sha256_hex};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

/// Everything known about a participant. Two participants with the same
/// fingerprint run the same program with the same settings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineIdentity {
    /// The participant's name in the experiment.
    pub name: String,
    /// `native`, `uci`, or `random`.
    pub kind: String,
    /// The name and version the program gives itself.
    pub program: String,
    /// The author the program names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    /// The checksum of the executable. For native engines, that is the arena.
    pub binary_sha256: String,
    /// The settings in effect, including the engine's own defaults.
    pub configuration: BTreeMap<String, String>,
    /// Optional settings the engine does not support.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_options: Vec<String>,
    /// What the engine said while it was configured.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub messages: Vec<String>,
    /// Arguments of the executable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// Other files that determine how the engine plays.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<FileIdentity>,
    /// The budget.
    pub limits: String,
    /// The number of search threads, if known.
    pub threads: Option<u64>,
    /// A checksum of all of the above except the name and the messages.
    pub fingerprint: String,
}

/// A file that determines how an engine plays.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileIdentity {
    /// The file name without its directory.
    pub name: String,
    /// The checksum of the contents.
    pub sha256: String,
}

impl EngineIdentity {
    pub(super) fn native(config: &NativeConfig, limits: String) -> Result<Self, AgentError> {
        let failed = |message| AgentError::new(FailureKind::Startup, message);
        let mut configuration: BTreeMap<String, String> = config
            .search_config()
            .map_err(failed)?
            .to_string()
            .split(' ')
            .filter_map(|setting| setting.split_once('='))
            .map(|(key, value)| (key.to_owned(), value.to_owned()))
            .collect();
        let evaluator = config.standard_evaluator().map_err(failed)?;
        // The name chosen in the file, and all weights it stands for.
        configuration.insert("evaluator".to_owned(), config.evaluator.clone());
        configuration.insert(
            "evaluator_sha256".to_owned(),
            sha256_hex(format!("{evaluator:?}").as_bytes()),
        );
        Ok(Self {
            name: config.name.clone(),
            kind: "native".to_owned(),
            program: concat!("RinChess ", env!("CARGO_PKG_VERSION")).to_owned(),
            author: None,
            binary_sha256: own_sha256()?,
            configuration,
            skipped_options: Vec::new(),
            messages: Vec::new(),
            args: Vec::new(),
            files: Vec::new(),
            limits,
            threads: Some(1),
            fingerprint: String::new(),
        }
        .with_fingerprint())
    }

    pub(super) fn random(config: &RandomConfig, limits: String) -> Result<Self, AgentError> {
        Ok(Self {
            name: config.name.clone(),
            kind: "random".to_owned(),
            program: "random legal moves".to_owned(),
            author: None,
            binary_sha256: own_sha256()?,
            configuration: BTreeMap::new(),
            skipped_options: Vec::new(),
            messages: Vec::new(),
            args: Vec::new(),
            files: Vec::new(),
            limits,
            threads: Some(1),
            fingerprint: String::new(),
        }
        .with_fingerprint())
    }

    /// Describes a running UCI engine.
    ///
    /// # Errors
    ///
    /// Fails if one of its files cannot be read.
    pub fn uci(config: &UciConfig, agent: &UciAgent, limits: String) -> Result<Self, AgentError> {
        let files = config
            .fingerprint_files
            .iter()
            .map(|path| {
                Ok(FileIdentity {
                    name: path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                    sha256: file_sha256(path)?,
                })
            })
            .collect::<Result<_, AgentError>>()?;
        let configuration = agent.effective_options();
        let threads = configuration
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("threads"))
            .and_then(|(_, value)| value.parse().ok());
        Ok(Self {
            name: config.name.clone(),
            kind: "uci".to_owned(),
            program: agent.program().unwrap_or("unnamed").to_owned(),
            author: agent.author().map(str::to_owned),
            binary_sha256: file_sha256(&config.command)?,
            configuration,
            skipped_options: agent.skipped_options().to_vec(),
            messages: agent.messages().to_vec(),
            args: config.args.clone(),
            files,
            limits,
            threads,
            fingerprint: String::new(),
        }
        .with_fingerprint())
    }

    fn with_fingerprint(mut self) -> Self {
        let relevant = Self {
            name: String::new(),
            messages: Vec::new(),
            fingerprint: String::new(),
            ..self.clone()
        };
        let text = serde_json::to_string(&relevant).expect("an identity contains only plain data");
        self.fingerprint = sha256_hex(text.as_bytes())[..16].to_owned();
        self
    }
}

fn file_sha256(path: &Path) -> Result<String, AgentError> {
    sha256_file(path).map_err(|error| {
        AgentError::new(FailureKind::Startup, format!("{}: {error}", path.display()))
    })
}

/// Returns the checksum of the running executable, which contains the native
/// engines.
fn own_sha256() -> Result<String, AgentError> {
    static CHECKSUM: OnceLock<Result<String, String>> = OnceLock::new();
    CHECKSUM
        .get_or_init(|| {
            std::env::current_exe()
                .and_then(|path| sha256_file(&path))
                .map_err(|error| format!("cannot identify the arena executable: {error}"))
        })
        .clone()
        .map_err(|message| AgentError::new(FailureKind::Startup, message))
}
