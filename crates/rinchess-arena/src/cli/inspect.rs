//! The command that shows what a UCI engine says about itself.

use super::arguments::Arguments;
use super::{CliError, Status, cancel_on_signals};
use rinchess_arena::agent::{Agent, Budget, GameContext, MoveLimits};
use rinchess_arena::agents::EngineIdentity;
use rinchess_arena::agents::uci::{OptionKind, UciAgent};
use rinchess_arena::config::{LimitConfig, OptionList, ProcessConfig, UciConfig};
use rinchess_core::{Color, Game};
use std::time::Duration;

pub(super) fn inspect(mut arguments: Arguments) -> Result<Status, CliError> {
    let args = match arguments.0.iter().position(|argument| argument == "--") {
        Some(index) => {
            let args = arguments.0.split_off(index + 1);
            arguments.0.pop();
            args
        }
        None => Vec::new(),
    };
    let command = std::path::absolute(arguments.path("executable")?)?;
    let config = UciConfig {
        name: "engine".to_owned(),
        command,
        args,
        working_dir: None,
        fingerprint_files: Vec::new(),
        keep_alive: false,
        limits: None,
        options: OptionList::default(),
        optional_options: OptionList::default(),
    };
    let limits = LimitConfig::Movetime { movetime_ms: 100 };
    let timeouts = ProcessConfig::default();
    let mut agent =
        UciAgent::start(&config, timeouts, cancel_on_signals()?).map_err(CliError::failure)?;
    let identity =
        EngineIdentity::uci(&config, &agent, limits.to_string()).map_err(CliError::failure)?;
    println!("Name:    {}", identity.program);
    println!(
        "Author:  {}",
        identity.author.as_deref().unwrap_or("not given")
    );
    println!("SHA-256: {}", identity.binary_sha256);
    println!("Options:");
    for option in agent.options() {
        let default = option.default().unwrap_or_default();
        let details = match &option.kind {
            OptionKind::Check { .. } => format!("check, default {default}"),
            OptionKind::Spin { min, max, .. } => {
                let bound = |bound: Option<i64>| bound.map_or("?".to_owned(), |b| b.to_string());
                format!(
                    "spin, default {default}, {} to {}",
                    bound(*min),
                    bound(*max)
                )
            }
            OptionKind::Combo { values, .. } => {
                format!("combo, default {default}, one of {}", values.join(", "))
            }
            OptionKind::Button => "button".to_owned(),
            OptionKind::String { .. } => format!("string, default {default:?}"),
        };
        println!("  {}: {details}", option.name);
    }
    let context = GameContext {
        game_id: "inspection",
        color: Color::White,
        seed: 0,
        initial_fen: None,
    };
    let budget = Budget::Movetime(Duration::from_millis(100));
    let limits = MoveLimits {
        budget,
        watchdog: Duration::from_secs(5),
    };
    let decision = agent
        .new_game(&context)
        .and_then(|()| agent.decide(&Game::new(), &limits))
        .map_err(|error| CliError::failure(format!("test search: {error}")))?;
    println!("Test search of 100 ms: {:?}", decision.action);
    println!(
        "  {}",
        serde_json::to_string(&decision.info).unwrap_or_default()
    );
    Ok(Status::Success)
}
