//! What makes an experiment unusable, and what is allowed but may surprise.

use super::{DrawPolicy, EngineConfig, ExperimentConfig, Format, LimitConfig};
use crate::openings::OpeningSuite;

impl ExperimentConfig {
    pub(super) fn problems(&self) -> Vec<String> {
        let mut problems = Vec::new();
        let mut require = |condition: bool, message: &dyn Fn() -> String| {
            if !condition {
                problems.push(message());
            }
        };
        let tournament = &self.tournament;
        require(is_name(&self.name), &|| {
            format!(
                "name {:?} may only contain letters, digits, '-', '_', and '.'",
                self.name
            )
        });
        require(i64::try_from(self.seed).is_ok(), &|| {
            "seed is too large".to_owned()
        });

        let engines = self.engines.len();
        match tournament.format {
            Format::Match => require(engines == 2, &|| {
                format!("a match needs exactly 2 engines, not {engines}")
            }),
            Format::SelfPlay => require(engines == 1, &|| {
                format!("self-play needs exactly 1 engine, not {engines}")
            }),
            Format::RoundRobin | Format::Comparison => require(engines >= 2, &|| {
                format!("this format needs at least 2 engines, not {engines}")
            }),
        }
        if self.is_paired() {
            require(tournament.format != Format::SelfPlay, &|| {
                "self-play cannot be paired, since both players are the same".to_owned()
            });
            require(tournament.pairs.is_some_and(|n| n > 0), &|| {
                "tournament.pairs must be given and positive".to_owned()
            });
            require(tournament.games.is_none(), &|| {
                "tournament.games contradicts paired openings; use pairs".to_owned()
            });
        } else {
            require(tournament.games.is_some_and(|n| n > 0), &|| {
                "tournament.games must be given and positive if openings are not paired".to_owned()
            });
            require(tournament.pairs.is_none(), &|| {
                "tournament.pairs contradicts openings that are not paired; use games".to_owned()
            });
        }
        require(tournament.rounds > 0, &|| {
            "tournament.rounds must be positive".to_owned()
        });
        require((1..=1024).contains(&tournament.concurrency), &|| {
            "tournament.concurrency must be between 1 and 1024".to_owned()
        });
        require(tournament.max_plies != Some(0), &|| {
            "tournament.max_plies must be positive".to_owned()
        });
        if let Some(baseline) = &tournament.baseline {
            require(tournament.format == Format::Comparison, &|| {
                "tournament.baseline is only meaningful in a comparison".to_owned()
            });
            require(self.engines.iter().any(|e| e.name() == baseline), &|| {
                format!("tournament.baseline {baseline:?} is not an engine")
            });
        }
        for (name, value) in [
            ("startup_timeout_ms", self.process.startup_timeout_ms),
            ("ready_timeout_ms", self.process.ready_timeout_ms),
            ("search_timeout_ms", self.process.search_timeout_ms),
            ("stop_timeout_ms", self.process.stop_timeout_ms),
        ] {
            require(value > 0, &|| format!("process.{name} must be positive"));
        }
        require(
            (1_000..=1_000_000).contains(&self.statistics.bootstrap_samples),
            &|| "statistics.bootstrap_samples must be between 1000 and 1000000".to_owned(),
        );
        problems.extend(limit_problem("limits", self.limits));
        problems.extend(self.sprt_problems());

        for (index, engine) in self.engines.iter().enumerate() {
            let name = engine.name();
            if !is_label(name) {
                problems.push(format!(
                    "engine name {name:?} must be printable ASCII without quotes or backslashes"
                ));
            }
            if self.engines[..index]
                .iter()
                .any(|other| other.name() == name)
            {
                problems.push(format!("engine name {name:?} is not unique"));
            }
            if let Some(limits) = engine.own_limits() {
                problems.extend(limit_problem(&format!("engine {name}: limits"), limits));
            }
            problems.extend(
                self.engine_problems(engine)
                    .into_iter()
                    .map(|problem| format!("engine {name}: {problem}")),
            );
        }
        problems
    }

    fn engine_problems(&self, engine: &EngineConfig) -> Vec<String> {
        let mut problems = Vec::new();
        match engine {
            EngineConfig::Native(native) => {
                match native.search_config() {
                    Ok(config) => {
                        let has_depth = matches!(self.limits_of(engine), LimitConfig::Depth { .. });
                        if !config.iterative_deepening && !has_depth {
                            problems.push(
                                "without iterative_deepening, a search has no result until it is \
                                 finished, so only depth limits are possible"
                                    .to_owned(),
                            );
                        }
                    }
                    Err(error) => problems.push(error),
                }
                problems.extend(native.standard_evaluator().err());
            }
            EngineConfig::Uci(uci) => {
                if self.tournament.draw_policy == DrawPolicy::Strict {
                    problems.push(
                        "UCI cannot express draw claims, so draw_policy must be auto-claim"
                            .to_owned(),
                    );
                }
                for path in std::iter::once(&uci.command).chain(&uci.fingerprint_files) {
                    if !path.is_file() {
                        problems.push(format!("{} is not a file", path.display()));
                    }
                }
                if let Some(path) = &uci.working_dir
                    && !path.is_dir()
                {
                    problems.push(format!("{} is not a directory", path.display()));
                }
                for (name, value) in uci.options.0.iter().chain(&uci.optional_options.0) {
                    if name.contains(['\n', '\r']) || value.to_string().contains(['\n', '\r']) {
                        problems.push(format!("option {name:?} contains a line break"));
                    }
                }
                let mut names: Vec<_> = uci
                    .options
                    .0
                    .iter()
                    .chain(&uci.optional_options.0)
                    .map(|(name, _)| name.to_ascii_lowercase())
                    .collect();
                names.sort_unstable();
                if let Some(twice) = names.windows(2).find(|pair| pair[0] == pair[1]) {
                    problems.push(format!("option {:?} is given twice", twice[0]));
                }
            }
            EngineConfig::Random(_) => {}
        }
        problems
    }

    fn sprt_problems(&self) -> Vec<String> {
        let Some(sprt) = self.sprt else {
            return Vec::new();
        };
        let mut problems = Vec::new();
        if self.tournament.format != Format::Match || !self.is_paired() {
            problems.push("sprt needs the format match and paired openings".to_owned());
        }
        let is_elo = |elo: f64| elo.is_finite() && elo.abs() <= 1_000.0;
        if !(is_elo(sprt.elo0) && is_elo(sprt.elo1) && sprt.elo0 < sprt.elo1) {
            problems.push("sprt needs elo0 < elo1, both within ±1000".to_owned());
        }
        let is_risk = |p: f64| p > 0.0 && p < 0.5;
        if !(is_risk(sprt.alpha) && is_risk(sprt.beta)) {
            problems.push("sprt.alpha and sprt.beta must be between 0 and 0.5".to_owned());
        }
        if self.openings.replacement && !sprt.allow_repeated_openings {
            problems.push(
                "sprt assumes independent pairs, which repeated openings violate; use \
                 replacement = false or set sprt.allow_repeated_openings"
                    .to_owned(),
            );
        }
        problems
    }

    pub(super) fn problems_with(&self, suite: &OpeningSuite) -> Vec<String> {
        let mut problems = Vec::new();
        let needed = self.openings_per_pairing();
        let available = suite.openings.len();
        if !self.openings.replacement && needed > available {
            problems.push(format!(
                "each pairing needs {needed} openings, but the suite has only {available}; reduce \
                 the number of games or set openings.replacement = true"
            ));
        }
        if self.tournament.draw_policy == DrawPolicy::AutoClaim {
            for opening in &suite.openings {
                if opening.is_claimable_draw() {
                    problems.push(format!(
                        "opening {:?} would be claimed as a draw before the first move",
                        opening.id
                    ));
                }
            }
        }
        problems
    }

    pub(super) fn warnings(&self, suite: &OpeningSuite) -> Vec<String> {
        let mut warnings = suite.warnings.clone();
        for engine in &self.engines {
            if let Some(limits) = engine.own_limits()
                && limits != self.limits
            {
                warnings.push(format!(
                    "asymmetric budgets: {} plays with {limits} instead of {}",
                    engine.name(),
                    self.limits
                ));
            }
            if let (EngineConfig::Uci(_), None) = (engine, engine.threads()) {
                warnings.push(format!(
                    "{} has no Threads option set, so its CPU use is unknown",
                    engine.name()
                ));
            }
        }
        let has_random = self
            .engines
            .iter()
            .any(|e| matches!(e, EngineConfig::Random(_)));
        let is_timed = self.is_timed();
        if self.openings.replacement && !has_random && !is_timed {
            warnings.push(
                "openings may repeat, and deterministic engines then play identical games, which \
                 add no information"
                    .to_owned(),
            );
        }
        if is_timed && self.tournament.concurrency > 1 {
            warnings.push(
                "timed budgets with several workers: contention affects playing strength; use \
                 concurrency = 1 for strict comparisons"
                    .to_owned(),
            );
        }
        let has_native = self
            .engines
            .iter()
            .any(|e| matches!(e, EngineConfig::Native(_)));
        let has_uci = self
            .engines
            .iter()
            .any(|e| matches!(e, EngineConfig::Uci(_)));
        if matches!(self.limits, LimitConfig::Nodes { .. }) && has_uci {
            warnings.push(format!(
                "node counts of independent engines are not comparable{}",
                if has_native {
                    ", unless the UCI engine is RinChess itself"
                } else {
                    ""
                }
            ));
        }
        warnings
    }
}

fn limit_problem(place: &str, limits: LimitConfig) -> Option<String> {
    // A day per move or game is far beyond any sensible budget, and keeps all
    // time arithmetic away from overflow.
    const DAY_MS: u64 = 86_400_000;
    let problem = match limits {
        LimitConfig::Depth { depth } => {
            (!(1..=128).contains(&depth)).then_some("depth must be between 1 and 128")
        }
        LimitConfig::Nodes { nodes } => {
            (nodes == 0 || i64::try_from(nodes).is_err()).then_some("nodes must be positive")
        }
        LimitConfig::Movetime { movetime_ms } => (!(1..=DAY_MS).contains(&movetime_ms))
            .then_some("movetime_ms must be positive and at most a day"),
        LimitConfig::Clock {
            initial_time_ms,
            increment_ms,
        } => (!(1..=DAY_MS).contains(&initial_time_ms) || increment_ms > DAY_MS)
            .then_some("initial_time_ms must be positive, and no time longer than a day"),
    };
    problem.map(|problem| format!("{place}: {problem}"))
}

/// Returns whether a text is usable as a file name on every system.
pub(crate) fn is_name(text: &str) -> bool {
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    (1..=100).contains(&text.len()) && text.chars().all(allowed) && !text.starts_with('.')
}

/// Returns whether a text can appear in tables and PGN tags without escaping.
pub(crate) fn is_label(text: &str) -> bool {
    let allowed = |c: char| (c.is_ascii_graphic() || c == ' ') && !matches!(c, '"' | '\\' | '|');
    (1..=100).contains(&text.len()) && text.trim() == text && text.chars().all(allowed)
}
