//! Games as records: the moves before the start and the actions that were played.
//!
//! A record is all that is needed to see every state of an episode again, because
//! an episode is determined by its start, its rules, and its actions. Records are
//! replayed with [`Episode`], so there is no second definition of a rule, a
//! reward, or an observation.

use crate::encode::{
    ActionCode, KIND_CLAIM, KIND_CLAIM_WITH, KIND_PLAY, NO_SQUARE, Observation, Perspective,
};
use crate::episode::{Episode, EpisodeAction, EpisodeRules, StartError, Status, Transition};
use crate::vector::{ObservationBatch, StepBatch};
use rayon::prelude::*;
use rinchess_core::{DrawClaim, Move, MoveList, Position};
use std::fmt;

/// The largest promotion in an [`ActionCode`].
const QUEEN: u8 = 4;

/// A move of either player without the position it belongs to, in 16 bits.
///
/// Bits 0-5 are the origin and 6-11 the destination, both as absolute squares,
/// and 12-14 the promotion as in [`ActionCode`]. Unlike [`Move`], it does not say
/// whether something is captured, so it has to be looked up among the legal moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MoveCode(u16);

impl MoveCode {
    /// Encodes a move.
    pub fn new(mv: Move) -> Self {
        let promotion = mv.promotion().map_or(0, |piece| 1 + piece as u16);
        Self(mv.from().index() as u16 | (mv.to().index() as u16) << 6 | promotion << 12)
    }

    /// Reads the result of [`bits`](Self::bits). Any number is accepted, but not
    /// every number will be [found](Self::find).
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Returns the number.
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Returns the legal move with this code.
    pub fn find(self, position: &Position) -> Option<Move> {
        let mut moves = MoveList::new();
        position.legal_moves_into(&mut moves);
        moves.iter().copied().find(|&mv| Self::new(mv) == self)
    }
}

/// One episode that started from the initial position of chess.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Record {
    /// The moves before the start. They are history and cost nothing of the limit.
    pub moves: Vec<MoveCode>,
    /// What was played, as the players saw it.
    pub actions: Vec<ActionCode>,
}

/// Why a record is not an episode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordError {
    /// The start is not possible.
    Start(StartError),
    /// Nothing was played.
    Empty,
    /// This is not the code of exactly one legal action.
    Action {
        /// The number of the action, from 0.
        ply: usize,
    },
    /// There is an action although the episode is over.
    AfterEnd {
        /// The number of the action, from 0.
        ply: usize,
    },
    /// The episode is not over after the last action.
    Unfinished,
    /// The record is too short.
    NoSuchPly {
        /// What was asked for.
        ply: usize,
    },
}

impl fmt::Display for RecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Start(error) => error.fmt(f),
            Self::Empty => f.write_str("nothing was played"),
            Self::Action { ply } => write!(f, "action {ply} is not possible"),
            Self::AfterEnd { ply } => write!(f, "action {ply} follows the end of the episode"),
            Self::Unfinished => f.write_str("the episode is not over"),
            Self::NoSuchPly { ply } => write!(f, "there is no action {ply}"),
        }
    }
}

impl std::error::Error for RecordError {}

/// Returns the action with a code, if it is possible.
fn find_action(
    episode: &Episode,
    code: ActionCode,
    perspective: Perspective,
) -> Option<EpisodeAction> {
    let position = episode.game().position();
    let is_reflected = perspective.is_reflected(position.side_to_move());
    let claim = match code.claim_rule {
        1 => Some(DrawClaim::ThreefoldRepetition),
        2 => Some(DrawClaim::FiftyMoveRule),
        _ => None,
    };
    if code.kind == KIND_CLAIM {
        let action = EpisodeAction::Claim(claim?);
        return (ActionCode::new(action, is_reflected) == code).then_some(action);
    }
    let mut moves = MoveList::new();
    position.legal_moves_into(&mut moves);
    let actions = moves.iter().map(|&mv| match (code.kind, claim) {
        (KIND_CLAIM_WITH, Some(claim)) => EpisodeAction::ClaimWith(claim, mv),
        _ => EpisodeAction::Play(mv),
    });
    let mut found = actions.filter(|&action| ActionCode::new(action, is_reflected) == code);
    // Codes of different legal moves differ, so the first is the only one.
    found.next()
}

/// Plays action `ply` of a record.
fn act(
    episode: &mut Episode,
    record: &Record,
    ply: usize,
    perspective: Perspective,
) -> Result<Transition, RecordError> {
    let code = *record
        .actions
        .get(ply)
        .ok_or(RecordError::NoSuchPly { ply })?;
    if episode.status() != Status::Active {
        return Err(RecordError::AfterEnd { ply });
    }
    let error = RecordError::Action { ply };
    let action = find_action(episode, code, perspective).ok_or(error.clone())?;
    episode.act(action).map_err(|_| error)
}

fn begin(record: &Record, rules: EpisodeRules) -> Result<Episode, RecordError> {
    Episode::from_codes(&record.moves, rules).map_err(RecordError::Start)
}

/// Replays a complete record and returns its last transition.
///
/// # Errors
///
/// Fails unless the start can be played, every action is possible, and the episode
/// ends with the last action.
pub fn check(
    record: &Record,
    rules: EpisodeRules,
    perspective: Perspective,
) -> Result<Transition, RecordError> {
    let mut episode = begin(record, rules)?;
    let mut last = Err(RecordError::Empty);
    for ply in 0..record.actions.len() {
        last = Ok(act(&mut episode, record, ply, perspective)?);
    }
    let last = last?;
    match last.status {
        Status::Active => Err(RecordError::Unfinished),
        _ => Ok(last),
    }
}

/// Returns the position after some moves, where an episode can start.
///
/// # Errors
///
/// Fails if a move is illegal or the start would be terminal under the rules.
pub fn start_position(moves: &[MoveCode], rules: EpisodeRules) -> Result<Position, StartError> {
    Ok(Episode::from_codes(moves, rules)?.game().position().clone())
}

/// Some transitions, in the order in which they were asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct RowBatch {
    /// What the actors saw.
    pub before: ObservationBatch,
    /// The indices of the actions in `before`.
    pub action: Vec<i64>,
    /// The codes of the actions.
    pub codes: Vec<ActionCode>,
    /// What the actions did.
    pub step: StepBatch,
    /// The states afterwards, also of episodes that are over.
    pub after: ObservationBatch,
}

struct Row {
    before: Observation,
    action: i64,
    code: ActionCode,
    transition: Transition,
    after: Observation,
}

/// Replays one record once and returns the rows of some plies, which are sorted.
fn replay(
    record: &Record,
    plies: &[usize],
    rules: EpisodeRules,
    perspective: Perspective,
    history: usize,
) -> Result<Vec<Row>, RecordError> {
    let mut episode = begin(record, rules)?;
    let mut found = Vec::with_capacity(plies.len());
    let mut next = 0;
    for &ply in plies {
        while next < ply {
            act(&mut episode, record, next, perspective)?;
            next += 1;
        }
        let before = Observation::of_episode(&episode, perspective, history);
        let transition = act(&mut episode, record, ply, perspective)?;
        next += 1;
        let code = record.actions[ply];
        let index = before
            .candidates
            .iter()
            .position(|candidate| candidate.code == code);
        found.push(Row {
            before,
            action: index.ok_or(RecordError::Action { ply })? as i64,
            code,
            transition,
            after: Observation::of_episode(&episode, perspective, history),
        });
    }
    Ok(found)
}

/// Rebuilds transitions, each given by the index of a record and a ply. Any order
/// and duplicates are allowed. Every record is replayed once, in parallel.
///
/// The generations are those of a slot that was new when the episode started.
///
/// # Errors
///
/// Returns the index of a record and what is wrong with it.
///
/// # Panics
///
/// Panics if there is no such record.
pub fn rows(
    records: &[Record],
    requests: &[(usize, usize)],
    rules: EpisodeRules,
    perspective: Perspective,
    history: usize,
) -> Result<RowBatch, (usize, RecordError)> {
    let mut plies: Vec<Vec<usize>> = vec![Vec::new(); records.len()];
    for &(record, ply) in requests {
        plies[record].push(ply);
    }
    let replayed: Vec<Result<Vec<Row>, RecordError>> = records
        .par_iter()
        .zip(&mut plies)
        .map(|(record, plies)| {
            plies.sort_unstable();
            plies.dedup();
            if plies.is_empty() {
                return Ok(Vec::new());
            }
            replay(record, plies, rules, perspective, history)
        })
        .collect();
    let mut found = Vec::with_capacity(records.len());
    for (index, rows) in replayed.into_iter().enumerate() {
        found.push(rows.map_err(|error| (index, error))?);
    }
    let rows: Vec<&Row> = requests
        .iter()
        .map(|&(record, ply)| {
            let place = plies[record]
                .binary_search(&ply)
                .expect("the ply was replayed");
            &found[record][place]
        })
        .collect();
    let generations = |first: i64| {
        requests
            .iter()
            .map(|&(_, ply)| ply as i64 + first)
            .collect()
    };
    let before: Vec<&Observation> = rows.iter().map(|row| &row.before).collect();
    let after: Vec<&Observation> = rows.iter().map(|row| &row.after).collect();
    let transitions: Vec<Option<Transition>> =
        rows.iter().map(|row| Some(row.transition)).collect();
    Ok(RowBatch {
        before: ObservationBatch::of(&before, history, generations(1)),
        action: rows.iter().map(|row| row.action).collect(),
        codes: rows.iter().map(|row| row.code).collect(),
        step: StepBatch::of(&transitions),
        after: ObservationBatch::of(&after, history, generations(2)),
    })
}

impl ActionCode {
    /// Returns the five numbers in the order of the tensor contract.
    pub const fn fields(self) -> [u8; 5] {
        [
            self.kind,
            self.claim_rule,
            self.from,
            self.to,
            self.promotion,
        ]
    }

    /// Reads the result of [`fields`](Self::fields).
    pub const fn from_fields([kind, claim_rule, from, to, promotion]: [u8; 5]) -> Self {
        Self {
            kind,
            claim_rule,
            from,
            to,
            promotion,
        }
    }

    /// Returns the move that was played, whose player sees the board reflected or
    /// not, or `None` for claims and impossible numbers.
    pub fn played(self, is_reflected: bool) -> Option<MoveCode> {
        let square = |square: u8| u16::from(if is_reflected { square ^ 56 } else { square });
        let is_move = self.kind == KIND_PLAY
            && self.from < NO_SQUARE
            && self.to < NO_SQUARE
            && self.promotion <= QUEEN;
        let promotion = u16::from(self.promotion) << 12;
        is_move.then(|| MoveCode(square(self.from) | square(self.to) << 6 | promotion))
    }
}
