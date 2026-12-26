//! Many independent episodes behind one call.
//!
//! A batch is validated completely before anything changes, so a rejected call
//! has no effect. The number of threads never influences a result.

use crate::encode::{
    ActionCode, CONTEXT_SIZE, Candidate, MAX_HISTORY, Observation, Perspective, View, candidates,
};
use crate::episode::{Episode, EpisodeRules, EpisodeStart, StartError, Status, Transition};
use crate::rng::Rng;
use rayon::prelude::*;
use std::fmt;

/// The action index that leaves a slot alone.
pub const NO_ACTION: i64 = -1;
/// Below this number of slots per thread, more threads cost more than they save.
const MIN_SLOTS_PER_THREAD: usize = 16;

/// The configuration of a [`VectorEnv`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VectorConfig {
    /// The number of slots.
    pub slots: usize,
    /// The rules of all episodes.
    pub rules: EpisodeRules,
    /// The point of view of all observations and actions.
    pub perspective: Perspective,
    /// The number of positions per observation: 1, 4, or 8.
    pub history: usize,
    /// The largest number of threads.
    pub workers: usize,
}

/// Why a batch was rejected. No slot has changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchError {
    /// The configuration is not possible.
    Config(String),
    /// An argument has the wrong size.
    Shape(String),
    /// Some slots cannot do what was asked. Contains each with an explanation.
    Slots(Vec<(usize, String)>),
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const SHOWN: usize = 5;
        match self {
            Self::Config(problem) | Self::Shape(problem) => f.write_str(problem),
            Self::Slots(problems) => {
                write!(f, "nothing was changed because of ")?;
                for (index, (slot, problem)) in problems.iter().take(SHOWN).enumerate() {
                    let separator = if index == 0 { "" } else { "; " };
                    write!(f, "{separator}slot {slot}: {problem}")?;
                }
                if problems.len() > SHOWN {
                    write!(f, "; and {} more", problems.len() - SHOWN)?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for BatchError {}

#[derive(Clone, Debug)]
struct Occupied {
    episode: Episode,
    candidates: Vec<Candidate>,
    repetitions: usize,
}

impl Occupied {
    fn new(episode: Episode, perspective: Perspective) -> Self {
        let mut state = Self {
            episode,
            candidates: Vec::new(),
            repetitions: 0,
        };
        state.refresh(perspective);
        state
    }

    fn refresh(&mut self, perspective: Perspective) {
        let game = self.episode.game();
        self.repetitions = game.repetition_count();
        self.candidates = candidates(game, self.episode.rules().draw_policy, perspective);
    }
}

#[derive(Clone, Debug, Default)]
struct Slot {
    /// Changes whenever the observation of the slot does. 0 before the first
    /// reset.
    generation: u64,
    state: Option<Occupied>,
}

/// The observations of all slots, in arrays whose first dimension is the slot.
///
/// `actions` is the second dimension of the action arrays: the largest number of
/// actions of any slot, but at least 1.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(missing_docs)] // Documented in `ARCHITECTURE.md`.
pub struct ObservationBatch {
    pub slots: usize,
    pub history: usize,
    pub actions: usize,
    pub pieces: Vec<u8>,
    pub history_pieces: Vec<u8>,
    pub history_valid: Vec<bool>,
    pub context: Vec<i32>,
    pub from_square: Vec<u8>,
    pub to_square: Vec<u8>,
    pub promotion: Vec<u8>,
    pub action_kind: Vec<u8>,
    pub claim_rule: Vec<u8>,
    pub legal_mask: Vec<bool>,
    pub action_count: Vec<i32>,
    pub generation: Vec<i64>,
}

impl ObservationBatch {
    /// Returns a batch of zeros and padding.
    fn empty(history: usize, actions: usize, generation: Vec<i64>) -> Self {
        let count = generation.len();
        Self {
            slots: count,
            history,
            actions,
            pieces: vec![0; count * 64],
            history_pieces: vec![0; count * history * 64],
            history_valid: vec![false; count * history],
            context: vec![0; count * CONTEXT_SIZE],
            from_square: vec![ActionCode::PADDING.from; count * actions],
            to_square: vec![ActionCode::PADDING.to; count * actions],
            promotion: vec![ActionCode::PADDING.promotion; count * actions],
            action_kind: vec![ActionCode::PADDING.kind; count * actions],
            claim_rule: vec![ActionCode::PADDING.claim_rule; count * actions],
            legal_mask: vec![false; count * actions],
            action_count: vec![0; count],
            generation,
        }
    }

    /// Collects single observations, whose generations are given by the caller.
    ///
    /// # Panics
    ///
    /// Panics if there is not one generation for each observation.
    pub fn of(observations: &[&Observation], history: usize, generation: Vec<i64>) -> Self {
        assert_eq!(observations.len(), generation.len());
        let widths = observations.iter().map(|seen| seen.candidates.len());
        let actions = widths.max().unwrap_or(0).max(1);
        let mut batch = Self::empty(history, actions, generation);
        for (row, seen) in observations.iter().enumerate() {
            batch.pieces[row * 64..][..64].copy_from_slice(&seen.boards[0]);
            for (index, board) in seen.boards.iter().take(history).enumerate() {
                let place = row * history + index;
                batch.history_pieces[place * 64..][..64].copy_from_slice(board);
                batch.history_valid[place] = true;
            }
            batch.context[row * CONTEXT_SIZE..][..CONTEXT_SIZE].copy_from_slice(&seen.context);
            batch.action_count[row] = seen.candidates.len() as i32;
            for (index, candidate) in seen.candidates.iter().enumerate() {
                let (place, code) = (row * actions + index, candidate.code);
                batch.from_square[place] = code.from;
                batch.to_square[place] = code.to;
                batch.promotion[place] = code.promotion;
                batch.action_kind[place] = code.kind;
                batch.claim_rule[place] = code.claim_rule;
                batch.legal_mask[place] = true;
            }
        }
        batch
    }
}

/// What a step did, in arrays with one element per slot.
#[derive(Clone, Debug, PartialEq)]
pub struct StepBatch {
    /// Whether the slot acted. The other arrays are 0 where it did not.
    pub stepped: Vec<bool>,
    /// The player who acted: 0 White, 1 Black.
    pub actor: Vec<u8>,
    /// The reward of that player.
    pub reward: Vec<f32>,
    /// Whether the game ended. There is no next state to bootstrap from.
    pub terminated: Vec<bool>,
    /// Whether the episode was cut off. The next state has a value.
    pub truncated: Vec<bool>,
    /// The number of the [`EndReason`](crate::episode::EndReason), or 0.
    pub reason: Vec<u8>,
}

impl StepBatch {
    /// Collects what happened in each slot, `None` where it did not act.
    pub fn of(transitions: &[Option<Transition>]) -> Self {
        let count = transitions.len();
        let mut batch = Self {
            stepped: vec![false; count],
            actor: vec![0; count],
            reward: vec![0.0; count],
            terminated: vec![false; count],
            truncated: vec![false; count],
            reason: vec![0; count],
        };
        for (slot, transition) in transitions.iter().enumerate() {
            let Some(transition) = transition else {
                continue;
            };
            batch.stepped[slot] = true;
            batch.actor[slot] = transition.actor.index() as u8;
            batch.reward[slot] = transition.reward;
            batch.terminated[slot] = matches!(transition.status, Status::Terminated(_));
            batch.truncated[slot] = transition.status == Status::Truncated;
            batch.reason[slot] = transition.status.reason().map_or(0, |reason| reason as u8);
        }
        batch
    }
}

/// A fixed number of slots with one episode each.
#[derive(Debug)]
pub struct VectorEnv {
    config: VectorConfig,
    slots: Vec<Slot>,
    pool: rayon::ThreadPool,
}

impl VectorEnv {
    /// Creates an environment whose slots are all inactive.
    ///
    /// # Errors
    ///
    /// Fails if the configuration is not possible.
    pub fn new(config: VectorConfig) -> Result<Self, BatchError> {
        let problem = |text: &str| Err(BatchError::Config(text.to_owned()));
        if config.slots == 0 {
            return problem("there must be at least one slot");
        }
        if ![1, 4, MAX_HISTORY].contains(&config.history) {
            return problem("history must be 1, 4, or 8");
        }
        if config.rules.max_plies == Some(0) {
            return problem("max_plies must be positive");
        }
        if !(1..=256).contains(&config.workers) {
            return problem("workers must be between 1 and 256");
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(config.workers)
            .thread_name(|index| format!("rinchess-rl-{index}"))
            .build()
            .map_err(|error| BatchError::Config(error.to_string()))?;
        Ok(Self {
            config,
            slots: vec![Slot::default(); config.slots],
            pool,
        })
    }

    /// Returns the configuration.
    pub fn config(&self) -> &VectorConfig {
        &self.config
    }

    /// Runs a function in the pool of this environment.
    pub fn install<R: Send>(&self, function: impl FnOnce() -> R + Send) -> R {
        self.pool.install(function)
    }

    /// Returns whether the calling thread does the work, because waking others up
    /// would take longer.
    fn is_serial(&self) -> bool {
        self.config.workers == 1 || self.slots.len() <= MIN_SLOTS_PER_THREAD
    }

    /// Returns the episode of a slot, unless it is inactive.
    ///
    /// # Panics
    ///
    /// Panics if there is no such slot.
    pub fn episode(&self, slot: usize) -> Option<&Episode> {
        self.slots[slot].state.as_ref().map(|state| &state.episode)
    }

    /// Returns the actions of a slot in the order of their indices. Empty if the
    /// slot is inactive or its game is over.
    ///
    /// # Panics
    ///
    /// Panics if there is no such slot.
    pub fn candidates(&self, slot: usize) -> &[Candidate] {
        let state = &self.slots[slot].state;
        state.as_ref().map_or(&[], |state| &state.candidates)
    }

    /// Returns the generation of a slot.
    ///
    /// # Panics
    ///
    /// Panics if there is no such slot.
    pub fn generation(&self, slot: usize) -> u64 {
        self.slots[slot].generation
    }

    fn check_slots(&self, slots: &[usize]) -> Result<(), BatchError> {
        let mut seen = vec![false; self.slots.len()];
        let mut problems = Vec::new();
        for &slot in slots {
            match seen.get_mut(slot) {
                None => problems.push((slot, "there is no such slot".to_owned())),
                Some(seen) if *seen => problems.push((slot, "named twice".to_owned())),
                Some(seen) => *seen = true,
            }
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(BatchError::Slots(problems))
        }
    }

    /// Starts new episodes in some slots, whatever state they are in.
    ///
    /// Terminal starts are errors unless `allow_terminal` is set. Then the slot
    /// is over from the beginning and has no actions.
    ///
    /// # Errors
    ///
    /// Fails without changing any slot if a slot does not exist or is named
    /// twice, or a start is not possible.
    pub fn reset(
        &mut self,
        slots: &[usize],
        starts: &[EpisodeStart],
        allow_terminal: bool,
    ) -> Result<(), BatchError> {
        if slots.len() != starts.len() {
            return Err(BatchError::Shape(format!(
                "{} starts for {} slots",
                starts.len(),
                slots.len()
            )));
        }
        self.check_slots(slots)?;
        let VectorConfig {
            rules, perspective, ..
        } = self.config;
        let create = |start: &EpisodeStart| -> Result<Occupied, StartError> {
            let episode = if allow_terminal {
                Episode::new_unchecked(start, rules)
            } else {
                Episode::new(start, rules)
            };
            Ok(Occupied::new(episode?, perspective))
        };
        let states: Vec<Result<Occupied, StartError>> = self.install(|| {
            starts
                .par_iter()
                .with_min_len(MIN_SLOTS_PER_THREAD)
                .map(create)
                .collect()
        });
        let mut accepted = Vec::with_capacity(states.len());
        let mut problems = Vec::new();
        for (&slot, state) in slots.iter().zip(states) {
            match state {
                Ok(state) => accepted.push(state),
                Err(error) => problems.push((slot, error.to_string())),
            }
        }
        if !problems.is_empty() {
            return Err(BatchError::Slots(problems));
        }
        for (&slot, state) in slots.iter().zip(accepted) {
            let slot = &mut self.slots[slot];
            slot.state = Some(state);
            slot.generation += 1;
        }
        Ok(())
    }

    /// Empties some slots. They accept no actions until they are reset.
    ///
    /// # Errors
    ///
    /// Fails without changing any slot if one does not exist or is named twice.
    pub fn deactivate(&mut self, slots: &[usize]) -> Result<(), BatchError> {
        self.check_slots(slots)?;
        for &slot in slots {
            let slot = &mut self.slots[slot];
            slot.state = None;
            slot.generation += 1;
        }
        Ok(())
    }

    /// Performs one action in every slot whose action is not [`NO_ACTION`].
    ///
    /// `generations` must contain, for these slots, the generation of the
    /// observation that the action was chosen for.
    ///
    /// # Errors
    ///
    /// Fails without changing any slot if one of them is inactive or over, or its
    /// action is outdated, padding, or out of range.
    pub fn step(&mut self, actions: &[i64], generations: &[i64]) -> Result<StepBatch, BatchError> {
        let count = self.slots.len();
        if actions.len() != count || generations.len() != count {
            return Err(BatchError::Shape(format!(
                "{} actions and {} generations for {count} slots",
                actions.len(),
                generations.len()
            )));
        }
        let problems: Vec<(usize, String)> = self
            .slots
            .iter()
            .zip(actions.iter().zip(generations))
            .enumerate()
            .filter(|(_, (_, (action, _)))| **action != NO_ACTION)
            .filter_map(|(index, (slot, (&action, &generation)))| {
                Some((index, slot.problem_with(action, generation)?))
            })
            .collect();
        if !problems.is_empty() {
            return Err(BatchError::Slots(problems));
        }

        let perspective = self.config.perspective;
        let act = |(slot, &action): (&mut Slot, &i64)| {
            (action != NO_ACTION).then(|| slot.act(action as usize, perspective))
        };
        let transitions: Vec<Option<Transition>> = if self.is_serial() {
            self.slots.iter_mut().zip(actions).map(act).collect()
        } else {
            let slots = &mut self.slots;
            self.pool.install(|| {
                slots
                    .par_iter_mut()
                    .zip(actions)
                    .with_min_len(MIN_SLOTS_PER_THREAD)
                    .map(act)
                    .collect()
            })
        };
        Ok(StepBatch::of(&transitions))
    }

    /// Chooses a uniformly random action for every slot that can act, and
    /// [`NO_ACTION`] for the others.
    ///
    /// The choice depends only on the seed, the slot, and its generation.
    pub fn random_actions(&self, seed: u64) -> Vec<i64> {
        self.slots
            .iter()
            .enumerate()
            .map(|(index, slot)| match &slot.state {
                Some(state) if state.episode.status() == Status::Active => {
                    let item = (index as u64) << 40 ^ slot.generation;
                    let mut rng = Rng::for_item(seed, "random-action", item);
                    rng.below(state.candidates.len()) as i64
                }
                _ => NO_ACTION,
            })
            .collect()
    }

    /// Observes all slots. Inactive slots contain only zeros and padding.
    pub fn observe(&self) -> ObservationBatch {
        let count = self.slots.len();
        let history = self.config.history;
        let actions = self
            .slots
            .iter()
            .filter_map(|slot| slot.state.as_ref())
            .map(|state| state.candidates.len())
            .max()
            .unwrap_or(0)
            .max(1);
        let generation = self.slots.iter().map(|slot| slot.generation as i64);
        let mut batch = ObservationBatch::empty(history, actions, generation.collect());
        let perspective = self.config.perspective;
        let rows = Rows {
            slots: &self.slots,
            history,
            actions,
            pieces: &mut batch.pieces,
            history_pieces: &mut batch.history_pieces,
            history_valid: &mut batch.history_valid,
            context: &mut batch.context,
            from_square: &mut batch.from_square,
            to_square: &mut batch.to_square,
            promotion: &mut batch.promotion,
            action_kind: &mut batch.action_kind,
            claim_rule: &mut batch.claim_rule,
            legal_mask: &mut batch.legal_mask,
            action_count: &mut batch.action_count,
        };
        let size = count
            .div_ceil(self.config.workers)
            .max(MIN_SLOTS_PER_THREAD);
        if self.is_serial() {
            rows.write(perspective, count);
        } else {
            self.install(|| rows.write(perspective, size));
        }
        batch
    }
}

impl Slot {
    fn problem_with(&self, action: i64, generation: i64) -> Option<String> {
        let Some(state) = &self.state else {
            return Some("the slot is inactive".to_owned());
        };
        if let Some(reason) = state.episode.status().reason() {
            return Some(format!("the episode has ended: {reason}"));
        }
        if generation != self.generation as i64 {
            return Some(format!(
                "the action is for generation {generation}, but the slot is at {}",
                self.generation
            ));
        }
        let count = state.candidates.len();
        (!(0..count as i64).contains(&action))
            .then(|| format!("action {action} is not one of the {count} legal actions"))
    }

    fn act(&mut self, action: usize, perspective: Perspective) -> Transition {
        let state = self.state.as_mut().expect("the slot was checked");
        let action = state.candidates[action].action;
        let transition = state
            .episode
            .act(action)
            .expect("candidates are possible actions");
        state.refresh(perspective);
        self.generation += 1;
        transition
    }
}

/// Exclusive access to a range of rows of a batch.
struct Rows<'a> {
    slots: &'a [Slot],
    history: usize,
    actions: usize,
    pieces: &'a mut [u8],
    history_pieces: &'a mut [u8],
    history_valid: &'a mut [bool],
    context: &'a mut [i32],
    from_square: &'a mut [u8],
    to_square: &'a mut [u8],
    promotion: &'a mut [u8],
    action_kind: &'a mut [u8],
    claim_rule: &'a mut [u8],
    legal_mask: &'a mut [bool],
    action_count: &'a mut [i32],
}

impl Rows<'_> {
    /// Writes all rows, dividing the range until it is no longer than `size`.
    fn write(self, perspective: Perspective, size: usize) {
        if self.slots.len() <= size {
            return self.write_here(perspective);
        }
        let middle = self.slots.len().div_ceil(2);
        let (history, actions) = (self.history, self.actions);
        let slots = self.slots.split_at(middle);
        let pieces = self.pieces.split_at_mut(middle * 64);
        let history_pieces = self.history_pieces.split_at_mut(middle * history * 64);
        let history_valid = self.history_valid.split_at_mut(middle * history);
        let context = self.context.split_at_mut(middle * CONTEXT_SIZE);
        let from_square = self.from_square.split_at_mut(middle * actions);
        let to_square = self.to_square.split_at_mut(middle * actions);
        let promotion = self.promotion.split_at_mut(middle * actions);
        let action_kind = self.action_kind.split_at_mut(middle * actions);
        let claim_rule = self.claim_rule.split_at_mut(middle * actions);
        let legal_mask = self.legal_mask.split_at_mut(middle * actions);
        let action_count = self.action_count.split_at_mut(middle);
        let low = Rows {
            slots: slots.0,
            history,
            actions,
            pieces: pieces.0,
            history_pieces: history_pieces.0,
            history_valid: history_valid.0,
            context: context.0,
            from_square: from_square.0,
            to_square: to_square.0,
            promotion: promotion.0,
            action_kind: action_kind.0,
            claim_rule: claim_rule.0,
            legal_mask: legal_mask.0,
            action_count: action_count.0,
        };
        let high = Rows {
            slots: slots.1,
            history,
            actions,
            pieces: pieces.1,
            history_pieces: history_pieces.1,
            history_valid: history_valid.1,
            context: context.1,
            from_square: from_square.1,
            to_square: to_square.1,
            promotion: promotion.1,
            action_kind: action_kind.1,
            claim_rule: claim_rule.1,
            legal_mask: legal_mask.1,
            action_count: action_count.1,
        };
        rayon::join(
            || low.write(perspective, size),
            || high.write(perspective, size),
        );
    }

    fn write_here(self, perspective: Perspective) {
        for (row, slot) in self.slots.iter().enumerate() {
            let Some(state) = &slot.state else {
                continue;
            };
            let view = View {
                game: state.episode.game(),
                repetitions: state.repetitions,
                perspective,
            };
            let first = row * self.history;
            for (index, frame) in state.episode.frames().take(self.history).enumerate() {
                let start = (first + index) * 64;
                view.write_board(frame, &mut self.history_pieces[start..start + 64]);
                self.history_valid[first + index] = true;
            }
            self.pieces[row * 64..(row + 1) * 64]
                .copy_from_slice(&self.history_pieces[first * 64..(first + 1) * 64]);
            view.write_context(&mut self.context[row * CONTEXT_SIZE..(row + 1) * CONTEXT_SIZE]);
            self.action_count[row] = state.candidates.len() as i32;
            let first = row * self.actions;
            for (index, candidate) in state.candidates.iter().enumerate() {
                let place = first + index;
                let code = candidate.code;
                self.from_square[place] = code.from;
                self.to_square[place] = code.to;
                self.promotion[place] = code.promotion;
                self.action_kind[place] = code.kind;
                self.claim_rule[place] = code.claim_rule;
                self.legal_mask[place] = true;
            }
        }
    }
}
