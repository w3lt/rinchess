//! Search configuration.

use std::fmt;
use std::str::FromStr;

/// Declares a plain struct of settings together with its text format, so that
/// the two cannot drift apart.
macro_rules! settings {
    (
        $(#[$meta:meta])*
        pub struct $name:ident {
            $($(#[$field_meta:meta])* $key:literal => $field:ident: $type:ty,)*
        }
    ) => {
        $(#[$meta])*
        pub struct $name {
            $($(#[$field_meta])* pub $field: $type,)*
        }

        impl $name {
            /// The keys of the text format, in the order they are written.
            pub const KEYS: &'static [&'static str] = &[$($key),*];

            /// Changes one setting given as text. The result is not validated
            /// as a whole; see [`validate`](Self::validate).
            ///
            /// # Errors
            ///
            /// Fails without a change if the key is unknown or the value cannot
            /// be parsed.
            pub fn set(&mut self, key: &str, value: &str) -> Result<(), ConfigError> {
                match key {
                    $($key => {
                        self.$field = value.parse().map_err(|_| ConfigError::InvalidValue {
                            key: $key,
                            value: value.to_owned(),
                        })?;
                    })*
                    _ => return Err(ConfigError::UnknownKey(key.to_owned())),
                }
                Ok(())
            }
        }

        /// Writes every setting as `key=value`, separated by spaces.
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                let mut separator = "";
                $(
                    write!(f, "{separator}{}={}", $key, self.$field)?;
                    separator = " ";
                )*
                let _ = separator;
                Ok(())
            }
        }
    };
}

settings! {
    /// Selects the algorithms used by a search.
    ///
    /// All fields are public, so a configuration is easily derived from a
    /// [`Preset`] or from another configuration. Combinations are checked by
    /// [`validate`](Self::validate) before a search engine accepts them.
    ///
    /// # Which settings change results
    ///
    /// For a completed fixed-depth search, every setting leaves the score
    /// unchanged except these two:
    ///
    /// - `quiescence` replaces the static evaluation of leaves by a search of
    ///   captures, promotions, and check evasions, and so defines a different
    ///   minimax problem. The same holds for `quiescence_max_ply`.
    /// - `tt_score_reuse` set to [`ScoreReuse::AtLeastDepth`] may replace the
    ///   value of a subtree by that of a deeper search of the same subtree.
    ///
    /// # Text format
    ///
    /// [`Display`](fmt::Display) writes all settings as `key=value` pairs and
    /// [`FromStr`] reads them back. When parsing, a preset name may come first,
    /// and omitted settings keep the value of that preset or else of the
    /// default configuration:
    ///
    /// ```
    /// use rinchess_search::{Preset, SearchConfig};
    ///
    /// let config: SearchConfig = "alpha-beta quiescence=true".parse()?;
    /// assert_eq!(
    ///     config,
    ///     SearchConfig { quiescence: true, ..Preset::AlphaBeta.config() }
    /// );
    /// assert_eq!(config.to_string().parse(), Ok(config));
    /// # Ok::<(), rinchess_search::ConfigError>(())
    /// ```
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct SearchConfig {
        /// Prune with alpha-beta windows. Without it, every node up to the
        /// search depth is visited, and no other optimization is available.
        "alpha_beta" => alpha_beta: bool,
        /// Resolve captures, promotions, and checks at the leaves.
        "quiescence" => quiescence: bool,
        /// The distance from the horizon at which quiescence stops trying
        /// captures. Nodes in check are always resolved.
        "quiescence_max_ply" => quiescence_max_ply: u8,
        /// Try the previous iteration's principal variation first.
        "order_pv" => order_pv: bool,
        /// Try the move stored in the transposition table early.
        "order_tt" => order_tt: bool,
        /// Try queen promotions early and underpromotions last.
        "order_promotions" => order_promotions: bool,
        /// Try captures before quiet moves, most valuable victim first and
        /// least valuable attacker second.
        "order_captures" => order_captures: bool,
        /// Try quiet moves that caused a cutoff at the same ply early.
        "killer_moves" => killer_moves: bool,
        /// Order quiet moves by how often they caused cutoffs.
        "history_heuristic" => history_heuristic: bool,
        /// Remember results in a transposition table.
        "transposition_table" => transposition_table: bool,
        /// When a stored score may replace a search.
        "tt_score_reuse" => tt_score_reuse: ScoreReuse,
        /// Transposition table size in MiB.
        "hash_mib" => hash_mib: usize,
        /// Search depth 1, 2, 3, and so on instead of only the final depth.
        "iterative_deepening" => iterative_deepening: bool,
        /// Test all but the first move of a node with a null window.
        "principal_variation_search" => principal_variation_search: bool,
        /// Start each iteration with a narrow window around the last score.
        "aspiration_windows" => aspiration_windows: bool,
        /// Initial distance in centipawns from the last score to either end of
        /// the aspiration window.
        "aspiration_margin" => aspiration_margin: u16,
    }
}

/// When a score from the transposition table may replace a search.
///
/// Both reusing policies also require that the stored value does not depend on
/// a game history different from the current one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScoreReuse {
    /// Never. The table only suggests moves.
    Never,
    /// Only scores of exactly the needed depth. This preserves the result of
    /// fixed-depth search.
    ExactDepth,
    /// Scores of at least the needed depth. This is stronger in play, but the
    /// result may come from a deeper search than requested.
    AtLeastDepth,
}

impl fmt::Display for ScoreReuse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Never => "never",
            Self::ExactDepth => "exact-depth",
            Self::AtLeastDepth => "at-least-depth",
        })
    }
}

impl FromStr for ScoreReuse {
    type Err = ();

    fn from_str(text: &str) -> Result<Self, ()> {
        match text {
            "never" => Ok(Self::Never),
            "exact-depth" => Ok(Self::ExactDepth),
            "at-least-depth" => Ok(Self::AtLeastDepth),
            _ => Err(()),
        }
    }
}

/// Named configurations.
///
/// Each preset adds techniques to the one before it. All except [`Full`]
/// search a single fixed depth, evaluate leaves statically, and give the same
/// score.
///
/// [`Full`]: Self::Full
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Preset {
    /// Full-width minimax without any optimization.
    PlainNegamax,
    /// Alpha-beta pruning, with moves in generation order.
    AlphaBeta,
    /// Alpha-beta with every ordering technique that needs no transposition
    /// table or iterative deepening.
    AlphaBetaOrdering,
    /// The above with a transposition table for moves and same-depth scores.
    AlphaBetaOrderingTable,
    /// Everything meant for play, including quiescence search and iterative
    /// deepening. The default.
    Full,
}

impl Preset {
    /// All presets, from the simplest to the most complete.
    pub const ALL: [Self; 5] = [
        Self::PlainNegamax,
        Self::AlphaBeta,
        Self::AlphaBetaOrdering,
        Self::AlphaBetaOrderingTable,
        Self::Full,
    ];

    /// Returns the name used in the text format.
    pub const fn name(self) -> &'static str {
        match self {
            Self::PlainNegamax => "plain-negamax",
            Self::AlphaBeta => "alpha-beta",
            Self::AlphaBetaOrdering => "alpha-beta-ordering",
            Self::AlphaBetaOrderingTable => "alpha-beta-ordering-tt",
            Self::Full => "full",
        }
    }

    /// Returns the preset with a name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|preset| preset.name() == name)
    }

    /// Returns the configuration.
    pub const fn config(self) -> SearchConfig {
        let mut config = SearchConfig {
            alpha_beta: false,
            quiescence: false,
            quiescence_max_ply: 32,
            order_pv: false,
            order_tt: false,
            order_promotions: false,
            order_captures: false,
            killer_moves: false,
            history_heuristic: false,
            transposition_table: false,
            tt_score_reuse: ScoreReuse::Never,
            hash_mib: 16,
            iterative_deepening: false,
            principal_variation_search: false,
            aspiration_windows: false,
            aspiration_margin: 30,
        };
        if matches!(self, Self::PlainNegamax) {
            return config;
        }
        config.alpha_beta = true;
        if matches!(self, Self::AlphaBeta) {
            return config;
        }
        config.order_promotions = true;
        config.order_captures = true;
        config.killer_moves = true;
        config.history_heuristic = true;
        if matches!(self, Self::AlphaBetaOrdering) {
            return config;
        }
        config.transposition_table = true;
        config.order_tt = true;
        config.tt_score_reuse = ScoreReuse::ExactDepth;
        if matches!(self, Self::AlphaBetaOrderingTable) {
            return config;
        }
        config.quiescence = true;
        config.order_pv = true;
        config.tt_score_reuse = ScoreReuse::AtLeastDepth;
        config.iterative_deepening = true;
        config.principal_variation_search = true;
        config
    }
}

impl fmt::Display for Preset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl Default for SearchConfig {
    fn default() -> Self {
        Preset::Full.config()
    }
}

impl SearchConfig {
    /// The largest quiescence depth. Together with the largest search depth it
    /// stays well below [`MAX_PLY`](crate::MAX_PLY).
    pub const MAX_QUIESCENCE_PLY: u8 = 64;
    /// The largest transposition table size: 64 GiB.
    pub const MAX_HASH_MIB: usize = 65_536;

    /// Checks that the settings make sense together.
    ///
    /// # Errors
    ///
    /// Returns the first violated rule. A technique whose prerequisite is
    /// missing is reported instead of being silently inactive.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let dependencies = [
            // Everything below only affects how much alpha-beta prunes.
            (self.order_pv, "order_pv", self.alpha_beta, "alpha_beta"),
            (
                self.order_promotions,
                "order_promotions",
                self.alpha_beta,
                "alpha_beta",
            ),
            (
                self.order_captures,
                "order_captures",
                self.alpha_beta,
                "alpha_beta",
            ),
            (
                self.killer_moves,
                "killer_moves",
                self.alpha_beta,
                "alpha_beta",
            ),
            (
                self.history_heuristic,
                "history_heuristic",
                self.alpha_beta,
                "alpha_beta",
            ),
            (
                self.transposition_table,
                "transposition_table",
                self.alpha_beta,
                "alpha_beta",
            ),
            (
                self.principal_variation_search,
                "principal_variation_search",
                self.alpha_beta,
                "alpha_beta",
            ),
            (
                self.aspiration_windows,
                "aspiration_windows",
                self.alpha_beta,
                "alpha_beta",
            ),
            // The information these use comes from earlier iterations.
            (
                self.aspiration_windows,
                "aspiration_windows",
                self.iterative_deepening,
                "iterative_deepening",
            ),
            (
                self.order_pv,
                "order_pv",
                self.iterative_deepening,
                "iterative_deepening",
            ),
            (
                self.order_tt,
                "order_tt",
                self.transposition_table,
                "transposition_table",
            ),
            (
                self.tt_score_reuse != ScoreReuse::Never,
                "tt_score_reuse",
                self.transposition_table,
                "transposition_table",
            ),
            (
                self.transposition_table,
                "transposition_table",
                self.order_tt || self.tt_score_reuse != ScoreReuse::Never,
                "order_tt or tt_score_reuse",
            ),
        ];
        for (enabled, technique, satisfied, requires) in dependencies {
            if enabled && !satisfied {
                return Err(ConfigError::MissingDependency {
                    technique,
                    requires,
                });
            }
        }
        let ranges = [
            (
                "quiescence_max_ply",
                usize::from(self.quiescence_max_ply),
                1,
                usize::from(Self::MAX_QUIESCENCE_PLY),
            ),
            ("hash_mib", self.hash_mib, 1, Self::MAX_HASH_MIB),
            (
                "aspiration_margin",
                usize::from(self.aspiration_margin),
                1,
                1_000,
            ),
        ];
        for (key, value, min, max) in ranges {
            if value < min || value > max {
                return Err(ConfigError::OutOfRange { key, min, max });
            }
        }
        Ok(())
    }

    /// Returns whether any move ordering technique is enabled.
    #[inline]
    pub(crate) const fn orders_moves(&self) -> bool {
        self.order_pv
            || self.order_tt
            || self.order_promotions
            || self.order_captures
            || self.killer_moves
            || self.history_heuristic
    }

    /// Applies a list of `key=value` settings separated by spaces, optionally
    /// preceded by a preset name that replaces all settings first.
    ///
    /// # Errors
    ///
    /// Fails without a change if the text is malformed or the result would be
    /// invalid.
    pub fn apply(&mut self, text: &str) -> Result<(), ConfigError> {
        let mut config = self.clone();
        for (index, word) in text.split_whitespace().enumerate() {
            match word.split_once('=') {
                Some((key, value)) => config.set(key, value)?,
                None => match Preset::from_name(word) {
                    Some(preset) if index == 0 => config = preset.config(),
                    _ => return Err(ConfigError::UnknownKey(word.to_owned())),
                },
            }
        }
        config.validate()?;
        *self = config;
        Ok(())
    }
}

impl FromStr for SearchConfig {
    type Err = ConfigError;

    /// Parses the text format and validates the result.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let mut config = Self::default();
        config.apply(text)?;
        Ok(config)
    }
}

/// Why a configuration was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// A technique is enabled without another one it builds on.
    MissingDependency {
        /// The enabled technique.
        technique: &'static str,
        /// What it needs.
        requires: &'static str,
    },
    /// A number is outside its permitted range.
    OutOfRange {
        /// The setting.
        key: &'static str,
        /// The smallest permitted value.
        min: usize,
        /// The largest permitted value.
        max: usize,
    },
    /// The text contains something that is neither a setting nor a preset.
    UnknownKey(String),
    /// A setting's value cannot be parsed.
    InvalidValue {
        /// The setting.
        key: &'static str,
        /// The rejected text.
        value: String,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingDependency {
                technique,
                requires,
            } => write!(f, "{technique} requires {requires}"),
            Self::OutOfRange { key, min, max } => {
                write!(f, "{key} must be between {min} and {max}")
            }
            Self::UnknownKey(key) => write!(f, "unknown setting {key:?}"),
            Self::InvalidValue { key, value } => write!(f, "invalid value {value:?} for {key}"),
        }
    }
}

impl std::error::Error for ConfigError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_valid_and_round_trip() {
        for preset in Preset::ALL {
            let config = preset.config();
            assert_eq!(config.validate(), Ok(()), "{preset}");
            assert_eq!(config.to_string().parse(), Ok(config.clone()));
            assert_eq!(preset.name().parse(), Ok(config));
        }
        assert_eq!(SearchConfig::default(), Preset::Full.config());
    }

    #[test]
    fn missing_dependencies_are_rejected() {
        for (text, technique, requires) in [
            (
                "plain-negamax principal_variation_search=true",
                "principal_variation_search",
                "alpha_beta",
            ),
            (
                "plain-negamax transposition_table=true order_tt=true",
                "transposition_table",
                "alpha_beta",
            ),
            (
                "alpha-beta aspiration_windows=true",
                "aspiration_windows",
                "iterative_deepening",
            ),
            (
                "alpha-beta order_tt=true",
                "order_tt",
                "transposition_table",
            ),
            (
                "alpha-beta tt_score_reuse=exact-depth",
                "tt_score_reuse",
                "transposition_table",
            ),
            (
                "alpha-beta order_pv=true",
                "order_pv",
                "iterative_deepening",
            ),
            (
                "alpha-beta transposition_table=true",
                "transposition_table",
                "order_tt or tt_score_reuse",
            ),
        ] {
            assert_eq!(
                text.parse::<SearchConfig>(),
                Err(ConfigError::MissingDependency {
                    technique,
                    requires
                }),
                "{text}"
            );
        }
    }

    #[test]
    fn malformed_text_is_rejected_without_a_change() {
        let mut config = Preset::AlphaBeta.config();
        for text in [
            "nonsense",
            "nonsense=1",
            "quiescence=maybe",
            "quiescence=true full",
            "hash_mib=0",
            "hash_mib=-1",
            "quiescence=true hash_mib=99999999",
            "aspiration_margin=0",
            "quiescence_max_ply=65",
        ] {
            assert!(config.apply(text).is_err(), "{text}");
            assert_eq!(config, Preset::AlphaBeta.config(), "{text}");
        }
    }
}
