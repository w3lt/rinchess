//! Agents that can be asked for the values of any number of boards.

use crate::about::{self, About};
use crate::runtime::{Device, Runtime};
use crate::tensors::{self, Port, Tensors};
use rayon::{ThreadPool, ThreadPoolBuilder};
use rinchess_core::Game;
use rinchess_rl::encode::{KIND_PLAY, Observation, Perspective};
use rinchess_rl::episode::DrawPolicy;
use std::num::NonZeroUsize;
use std::path::Path;
use std::{fmt, fs, io};

/// How an agent is evaluated. Nothing here changes a value beyond rounding.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Threads for each evaluation, 1 by default.
    pub threads: NonZeroUsize,
    /// The device, by default the processor.
    pub device: Device,
    /// At most so many boards at once, all by default. Memory grows with them:
    /// 128 boards of `pilot8` need about 2 GB.
    pub max_boards: Option<NonZeroUsize>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            threads: NonZeroUsize::MIN,
            device: Device::default(),
            max_boards: None,
        }
    }
}

/// What an agent thinks of one board.
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    /// The value of each candidate for the player to move, in their order.
    /// 1 is a win and -1 a loss, but nothing keeps the values in between.
    pub values: Vec<f32>,
    /// The index of the best candidate, or `None` if there is no candidate. Of
    /// equal ones it is the first.
    pub best: Option<usize>,
}

/// Why there is no agent or no evaluation.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The file cannot be read.
    Read(io::Error),
    /// The file is no agent that this engine can play.
    File(String),
    /// An observation does not fit to the agent.
    Observation {
        /// Its place in the call.
        board: usize,
        /// What is wrong.
        reason: String,
    },
    /// A legal action has a value that is not finite.
    NotFinite {
        /// Its place in the call.
        board: usize,
    },
    /// ONNX Runtime failed, or the threads could not be created.
    Runtime(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read(error) => write!(f, "the file cannot be read: {error}"),
            Self::File(reason) => write!(f, "the file cannot be played: {reason}"),
            Self::Observation { board, reason } => write!(f, "board {board}: {reason}"),
            Self::NotFinite { board } => {
                write!(
                    f,
                    "board {board}: a legal action has a value that is not finite"
                )
            }
            Self::Runtime(reason) => write!(f, "the evaluation failed: {reason}"),
        }
    }
}

impl std::error::Error for Error {}

/// A trained agent.
pub struct Agent {
    about: About,
    options: Options,
    /// The file, to open it again with other options.
    data: Vec<u8>,
    runtime: Runtime,
    pool: ThreadPool,
}

impl fmt::Debug for Agent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Agent")
            .field("about", &self.about)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl Agent {
    /// Reads a file that `export_agent.py` wrote.
    ///
    /// # Errors
    ///
    /// Fails if it cannot be read, or if anything about it is unknown.
    pub fn load(path: &Path, options: Options) -> Result<Self, Error> {
        let data = fs::read(path).map_err(Error::Read)?;
        let (runtime, pool) = open(&data, options)?;
        let metadata = runtime.metadata(about::KEY).map_err(failed)?;
        let text = metadata.ok_or_else(|| Error::File("it contains no agent".to_owned()))?;
        let about = About::parse(&text).map_err(Error::File)?;
        // The metadata only say what the exporter meant.
        for (expected, found) in [
            (tensors::inputs(about.history), runtime.inputs()),
            (tensors::outputs(), runtime.outputs()),
        ] {
            require_ports(&expected, &found).map_err(Error::File)?;
        }
        Ok(Self {
            about,
            options,
            data,
            runtime,
            pool,
        })
    }

    /// Returns which agent it is.
    pub fn about(&self) -> &About {
        &self.about
    }

    /// Changes the number of threads for each evaluation.
    ///
    /// # Errors
    ///
    /// Fails if the threads cannot be created. Then nothing changes.
    pub fn set_threads(&mut self, threads: NonZeroUsize) -> Result<(), Error> {
        let options = Options {
            threads,
            ..self.options
        };
        (self.runtime, self.pool) = open(&self.data, options)?;
        self.options = options;
        Ok(())
    }

    /// Returns a game as the agent sees it. Its candidates are in the order of
    /// the values. There are none if the game is over.
    pub fn observe(&self, game: &Game) -> Observation {
        Observation::of_game(
            game,
            DrawPolicy::AutoClaim,
            Perspective::Actor,
            self.about.history,
        )
    }

    /// Evaluates any number of boards, whose results have the same order.
    ///
    /// The last bits of a value depend on the other boards of the batch, because
    /// they change the order of sums.
    ///
    /// # Errors
    ///
    /// Fails for all boards if an observation is not one of [`observe`], if a
    /// legal value is not finite, or if ONNX Runtime fails.
    ///
    /// [`observe`]: Self::observe
    pub fn evaluate(&mut self, seen: &[&Observation]) -> Result<Vec<Evaluation>, Error> {
        for (board, one) in seen.iter().enumerate() {
            self.require_usable(one)
                .map_err(|reason| Error::Observation { board, reason })?;
        }
        let size = self
            .options
            .max_boards
            .map_or(seen.len(), NonZeroUsize::get);
        let mut found = Vec::with_capacity(seen.len());
        for part in seen.chunks(size.max(1)) {
            self.evaluate_part(part, &mut found)?;
        }
        Ok(found)
    }

    fn evaluate_part(
        &mut self,
        seen: &[&Observation],
        found: &mut Vec<Evaluation>,
    ) -> Result<(), Error> {
        let first = found.len();
        let history = self.about.history;
        let tensors = self
            .pool
            .install(|| Tensors::new(seen, history))
            .map_err(|error| Error::Observation {
                board: first + error.board,
                reason: error.to_string(),
            })?;
        let (values, chosen) = self.runtime.run(&tensors).map_err(failed)?;
        let counts = seen.iter().map(|one| one.candidates.len());
        interpret(counts, tensors.batch.actions, &values, &chosen, found)
    }

    fn require_usable(&self, seen: &Observation) -> Result<(), String> {
        let (positions, history) = (seen.boards.len(), self.about.history);
        if !(1..=history).contains(&positions) {
            return Err(format!(
                "{positions} positions, but the agent sees {history}"
            ));
        }
        if seen.candidates.iter().any(|one| one.code.kind != KIND_PLAY) {
            return Err("the agent never learned to claim a draw".to_owned());
        }
        Ok(())
    }
}

fn failed(error: impl fmt::Display) -> Error {
    Error::Runtime(error.to_string())
}

fn open(data: &[u8], options: Options) -> Result<(Runtime, ThreadPool), Error> {
    let pool = ThreadPoolBuilder::new()
        .num_threads(options.threads.get())
        .build()
        .map_err(failed)?;
    let runtime = Runtime::open(data, options.threads, options.device).map_err(Error::File)?;
    Ok((runtime, pool))
}

fn require_ports(expected: &[Port], found: &[Port]) -> Result<(), String> {
    if expected == found {
        return Ok(());
    }
    let wrong = expected.iter().zip(found).find(|(one, other)| one != other);
    Err(match wrong {
        Some((one, other)) => format!("{other:?} instead of {one:?}"),
        None => format!(
            "it has {} tensors instead of {}",
            found.len(),
            expected.len()
        ),
    })
}

/// Appends the evaluations of boards with so many candidates. `values` have
/// `actions` columns, and `chosen` are the best ones.
fn interpret(
    counts: impl ExactSizeIterator<Item = usize>,
    actions: usize,
    values: &[f32],
    chosen: &[i64],
    found: &mut Vec<Evaluation>,
) -> Result<(), Error> {
    if (values.len(), chosen.len()) != (counts.len() * actions, counts.len()) {
        return Err(Error::Runtime("the outputs have another size".to_owned()));
    }
    for ((count, row), &action) in counts.zip(values.chunks(actions)).zip(chosen) {
        let board = found.len();
        let values = row[..count].to_vec();
        if !values.iter().all(|value| value.is_finite()) {
            return Err(Error::NotFinite { board });
        }
        let best = usize::try_from(action).ok().filter(|&best| best < count);
        if best.is_none() && count > 0 {
            let reason = format!("board {board}: there is no action {action}");
            return Err(Error::Runtime(reason));
        }
        found.push(Evaluation { values, best });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn interpreted(values: &[f32], chosen: &[i64]) -> Result<Vec<Evaluation>, Error> {
        let mut found = Vec::new();
        interpret([2, 0].into_iter(), 3, values, chosen, &mut found).map(|()| found)
    }

    #[test]
    fn padding_may_be_anything_but_legal_values_must_be_finite() {
        let nan = f32::NAN;
        let found = interpreted(&[0.1, 0.2, nan, nan, nan, nan], &[1, 3]).unwrap();
        assert_eq!(
            (&found[0].values[..], found[0].best),
            (&[0.1, 0.2][..], Some(1))
        );
        assert_eq!((found[1].values.len(), found[1].best), (0, None));
        for bad in [nan, f32::INFINITY, f32::NEG_INFINITY] {
            let error = interpreted(&[0.1, bad, 0.0, 0.0, 0.0, 0.0], &[0, 3]).unwrap_err();
            assert!(matches!(error, Error::NotFinite { board: 0 }), "{error}");
        }
    }

    #[test]
    fn outputs_that_make_no_sense_are_errors() {
        for (values, chosen) in [
            (&[0.0; 6][..], &[2, 3][..]), // Padding was chosen.
            (&[0.0; 6], &[-1, 3]),
            (&[0.0; 5], &[0, 3]),
            (&[0.0; 6], &[0]),
        ] {
            let error = interpreted(values, chosen).unwrap_err();
            assert!(matches!(error, Error::Runtime(_)), "{error}");
        }
    }
}
