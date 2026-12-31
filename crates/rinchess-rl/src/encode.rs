//! Observations and actions as numbers.
//!
//! Everything here is part of the tensor contract described in
//! `ARCHITECTURE.md`. Changing a number or an order requires a new
//! [`CONTRACT_VERSION`].

use crate::episode::{DrawPolicy, Episode, EpisodeAction, Status};
use rinchess_core::{
    CastlingSide, Color, DrawClaim, Game, Move, MoveList, Piece, Position, Square,
};

/// The version of the tensor contract.
pub const CONTRACT_VERSION: u32 = 1;
/// The largest number of positions in an observation, including the current.
pub const MAX_HISTORY: usize = 8;
/// Stands for "no square" wherever a square is expected.
pub const NO_SQUARE: u8 = 64;
/// The number of integers in the context of an observation.
pub const CONTEXT_SIZE: usize = 11;
/// What the integers of the context mean, in order.
pub const CONTEXT_FIELDS: [&str; CONTEXT_SIZE] = [
    "side_to_move",
    "own_kingside",
    "own_queenside",
    "opponent_kingside",
    "opponent_queenside",
    "en_passant_target",
    "en_passant_legal",
    "halfmove_clock",
    "repetition_count",
    "claim_threefold",
    "claim_fifty",
];

/// Piece codes by absolute square: 0 empty, 1 to 6 White's pawn, knight, bishop,
/// rook, queen, and king, 7 to 12 Black's.
pub type Board = [u8; 64];

/// Returns the absolute piece codes of a position.
pub fn board(position: &Position) -> Board {
    Square::ALL.map(|square| position.piece_at(square).map_or(0, piece_code))
}

const fn piece_code(piece: Piece) -> u8 {
    1 + piece.piece_type.index() as u8 + 6 * piece.color.index() as u8
}

/// From which side a position is seen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Perspective {
    /// The player to move sits at the bottom and owns the pieces 1 to 6. For
    /// Black, ranks are reflected and colors exchanged. Files stay, so the
    /// kingside remains on the same side.
    #[default]
    Actor,
    /// White sits at the bottom and owns the pieces 1 to 6.
    Absolute,
}

impl Perspective {
    /// Returns whether positions with this player to move are reflected.
    pub fn is_reflected(self, side_to_move: Color) -> bool {
        self == Self::Actor && side_to_move == Color::Black
    }

    /// Returns the color that owns the pieces 1 to 6.
    fn first(self, side_to_move: Color) -> Color {
        match self {
            Self::Actor => side_to_move,
            Self::Absolute => Color::White,
        }
    }
}

const fn square_code(square: Square, is_reflected: bool) -> u8 {
    let index = square.index() as u8;
    if is_reflected { index ^ 56 } else { index }
}

/// Writes piece codes as seen from a side. If that is reflected, the ranks are, and
/// the colors are exchanged.
///
/// # Panics
///
/// Panics if the output does not have 64 elements.
pub fn orient(board: &Board, is_reflected: bool, output: &mut [u8]) {
    if !is_reflected {
        output.copy_from_slice(board);
        return;
    }
    for (square, code) in output.iter_mut().enumerate() {
        *code = match board[square ^ 56] {
            0 => 0,
            code @ 1..=6 => code + 6,
            code => code - 6,
        };
    }
}

/// The kind of an action. 0 marks padding.
pub const KIND_PLAY: u8 = 1;
/// A draw claim in the current position.
pub const KIND_CLAIM: u8 = 2;
/// A draw claim that declares a move.
pub const KIND_CLAIM_WITH: u8 = 3;

/// An action as it appears in tensors. The order of the fields is the order in
/// which candidates are sorted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ActionCode {
    /// [`KIND_PLAY`], [`KIND_CLAIM`], or [`KIND_CLAIM_WITH`].
    pub kind: u8,
    /// 0 none, 1 threefold repetition, 2 fifty-move rule.
    pub claim_rule: u8,
    /// The origin, or [`NO_SQUARE`].
    pub from: u8,
    /// The destination, or [`NO_SQUARE`]. For castling, that of the king.
    pub to: u8,
    /// 0 none, then knight, bishop, rook, queen.
    pub promotion: u8,
}

impl ActionCode {
    /// What unused places of a batch contain.
    pub const PADDING: Self = Self {
        kind: 0,
        claim_rule: 0,
        from: NO_SQUARE,
        to: NO_SQUARE,
        promotion: 0,
    };

    /// Encodes an action as seen from a side.
    pub fn new(action: EpisodeAction, is_reflected: bool) -> Self {
        let rule = |claim| match claim {
            DrawClaim::ThreefoldRepetition => 1,
            DrawClaim::FiftyMoveRule => 2,
        };
        let (kind, claim_rule, mv) = match action {
            EpisodeAction::Play(mv) => (KIND_PLAY, 0, Some(mv)),
            EpisodeAction::Claim(claim) => (KIND_CLAIM, rule(claim), None),
            EpisodeAction::ClaimWith(claim, mv) => (KIND_CLAIM_WITH, rule(claim), Some(mv)),
        };
        let square = |square: Option<Square>| {
            square.map_or(NO_SQUARE, |square| square_code(square, is_reflected))
        };
        Self {
            kind,
            claim_rule,
            from: square(mv.map(Move::from)),
            to: square(mv.map(Move::to)),
            promotion: mv
                .and_then(Move::promotion)
                .map_or(0, |piece| 1 + piece as u8),
        }
    }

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
}

/// An action with its code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    /// How it appears in tensors.
    pub code: ActionCode,
    /// What it does.
    pub action: EpisodeAction,
}

/// Lists all actions in a game that is not over, sorted by their codes. The
/// position in this list is the action index.
///
/// Claims are only listed under [`DrawPolicy::ExplicitClaim`].
pub fn candidates(game: &Game, policy: DrawPolicy, perspective: Perspective) -> Vec<Candidate> {
    if game.termination().is_some() {
        return Vec::new();
    }
    let position = game.position();
    let is_reflected = perspective.is_reflected(position.side_to_move());
    let mut moves = MoveList::new();
    position.legal_moves_into(&mut moves);
    let mut list = Vec::with_capacity(moves.len());
    let mut add = |action| {
        list.push(Candidate {
            code: ActionCode::new(action, is_reflected),
            action,
        });
    };
    for &mv in &moves {
        add(EpisodeAction::Play(mv));
    }
    if policy == DrawPolicy::ExplicitClaim {
        for claim in DrawClaim::ALL {
            if game.can_claim_draw(claim) {
                add(EpisodeAction::Claim(claim));
            }
            // How long the clock must have run before the declared move. The
            // third occurrence is at least eight plies after the first. This
            // only saves time: the core decides.
            let needed = match claim {
                DrawClaim::ThreefoldRepetition => 7,
                DrawClaim::FiftyMoveRule => 99,
            };
            if position.halfmove_clock() < needed {
                continue;
            }
            for &mv in &moves {
                if game.can_claim_draw_with(claim, mv) {
                    add(EpisodeAction::ClaimWith(claim, mv));
                }
            }
        }
    }
    list.sort_unstable_by_key(|candidate| candidate.code);
    list
}

/// Everything about a state that an observation contains, except relations.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    /// The game.
    pub game: &'a Game,
    /// How often the current position has occurred.
    pub repetitions: usize,
    /// The point of view.
    pub perspective: Perspective,
}

impl View<'_> {
    /// Writes the context, whose fields are named by [`CONTEXT_FIELDS`].
    ///
    /// # Panics
    ///
    /// Panics if the output does not have [`CONTEXT_SIZE`] elements.
    pub fn write_context(&self, output: &mut [i32]) {
        let position = self.game.position();
        let side = position.side_to_move();
        let first = self.perspective.first(side);
        let rights = position.castling_rights();
        let right = |color, side| i32::from(rights.has(color, side));
        let is_reflected = self.perspective.is_reflected(side);
        let target = position
            .en_passant_target()
            .map_or(NO_SQUARE, |square| square_code(square, is_reflected));
        output.copy_from_slice(&[
            side.index() as i32,
            right(first, CastlingSide::Kingside),
            right(first, CastlingSide::Queenside),
            right(!first, CastlingSide::Kingside),
            right(!first, CastlingSide::Queenside),
            i32::from(target),
            i32::from(position.legal_en_passant_target().is_some()),
            i32::try_from(position.halfmove_clock()).unwrap_or(i32::MAX),
            i32::try_from(self.repetitions).unwrap_or(i32::MAX),
            i32::from(self.game.can_claim_draw(DrawClaim::ThreefoldRepetition)),
            i32::from(self.game.can_claim_draw(DrawClaim::FiftyMoveRule)),
        ]);
    }

    /// Writes one position of the history, whoever was to move in it, as the
    /// player to move now sees it.
    ///
    /// # Panics
    ///
    /// Panics if the output does not have 64 elements.
    pub fn write_board(&self, board: &Board, output: &mut [u8]) {
        let side = self.game.position().side_to_move();
        orient(board, self.perspective.is_reflected(side), output);
    }
}

/// The observation of a single state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Observation {
    /// The latest positions, newest first. Shorter than the history asked for if
    /// the game has not had as many positions.
    pub boards: Vec<Board>,
    /// The context, see [`CONTEXT_FIELDS`].
    pub context: [i32; CONTEXT_SIZE],
    /// The actions in the order of their indices.
    pub candidates: Vec<Candidate>,
}

impl Observation {
    /// Observes an episode. A terminated episode has no actions, a truncated one
    /// still has them.
    pub fn of_episode(episode: &Episode, perspective: Perspective, history: usize) -> Self {
        let frames: Vec<Board> = episode.frames().take(history).copied().collect();
        Self::build(
            episode.game(),
            &frames,
            episode.rules().draw_policy,
            perspective,
            matches!(episode.status(), Status::Terminated(_)),
        )
    }

    /// Observes any game, for example one that the arena conducts. Equal to
    /// observing an episode with the same history.
    pub fn of_game(
        game: &Game,
        policy: DrawPolicy,
        perspective: Perspective,
        history: usize,
    ) -> Self {
        let mut frames = vec![board(game.position())];
        let mut earlier = game.clone();
        while frames.len() < history.clamp(1, MAX_HISTORY) && earlier.undo().is_some() {
            frames.push(board(earlier.position()));
        }
        let is_over = game.termination().is_some();
        Self::build(game, &frames, policy, perspective, is_over)
    }

    fn build(
        game: &Game,
        frames: &[Board],
        policy: DrawPolicy,
        perspective: Perspective,
        is_over: bool,
    ) -> Self {
        let view = View {
            game,
            repetitions: game.repetition_count(),
            perspective,
        };
        let mut context = [0; CONTEXT_SIZE];
        view.write_context(&mut context);
        let boards = frames
            .iter()
            .map(|frame| {
                let mut output = [0; 64];
                view.write_board(frame, &mut output);
                output
            })
            .collect();
        Self {
            boards,
            context,
            candidates: if is_over {
                Vec::new()
            } else {
                candidates(game, policy, perspective)
            },
        }
    }
}
