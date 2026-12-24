//! Handcrafted evaluation.
//!
//! Every parameter in this file was chosen by hand for RinChess from general
//! chess principles. None is tuned, and none comes from another engine.

use super::{Evaluator, MaterialValues};
use crate::Score;
use rinchess_core::attacks::{bishop_attacks, king_attacks, knight_attacks, rook_attacks};
use rinchess_core::{Bitboard, Color, File, PieceType, Position, Square};
use std::fmt;
use std::ops::{AddAssign, Mul, Sub};

/// A pair of centipawn values for the middlegame and the endgame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tapered {
    /// The value with all pieces on the board.
    pub middlegame: i32,
    /// The value with only kings and pawns left.
    pub endgame: i32,
}

/// The game phase with all pieces on the board.
const FULL_PHASE: i32 = 24;
/// The contribution of each piece type to the phase.
const PHASE_WEIGHTS: [i32; 6] = [0, 1, 1, 2, 4, 0];

impl Tapered {
    /// Creates a pair of values.
    pub const fn new(middlegame: i32, endgame: i32) -> Self {
        Self {
            middlegame,
            endgame,
        }
    }

    /// Interpolates linearly for a phase from 0 (endgame) to 24 (middlegame).
    ///
    /// Division truncates toward zero, so interpolating a negated pair negates
    /// the result. Color symmetry depends on this.
    #[inline]
    pub const fn interpolate(self, phase: i32) -> i32 {
        (self.middlegame * phase + self.endgame * (FULL_PHASE - phase)) / FULL_PHASE
    }
}

impl AddAssign for Tapered {
    #[inline]
    fn add_assign(&mut self, other: Self) {
        self.middlegame += other.middlegame;
        self.endgame += other.endgame;
    }
}

impl Sub for Tapered {
    type Output = Self;

    #[inline]
    fn sub(self, other: Self) -> Self {
        Self::new(
            self.middlegame - other.middlegame,
            self.endgame - other.endgame,
        )
    }
}

impl Mul<i32> for Tapered {
    type Output = Self;

    #[inline]
    fn mul(self, factor: i32) -> Self {
        Self::new(self.middlegame * factor, self.endgame * factor)
    }
}

/// One component of the classical evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Term {
    /// The value of the pieces.
    Material,
    /// Bonuses for where each piece stands.
    PieceSquares,
    /// Having both bishops.
    BishopPair,
    /// Pawns that no enemy pawn can stop, by rank.
    PassedPawns,
    /// Pawns without a friendly pawn on a neighboring file.
    IsolatedPawns,
    /// Several pawns on one file.
    DoubledPawns,
    /// Squares available to pieces.
    Mobility,
    /// Pawn cover and enemy pieces near the king.
    KingSafety,
}

impl Term {
    /// All terms, in the order they are reported.
    pub const ALL: [Self; 8] = [
        Self::Material,
        Self::PieceSquares,
        Self::BishopPair,
        Self::PassedPawns,
        Self::IsolatedPawns,
        Self::DoubledPawns,
        Self::Mobility,
        Self::KingSafety,
    ];

    /// Returns the name used in reports.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Material => "material",
            Self::PieceSquares => "piece-squares",
            Self::BishopPair => "bishop-pair",
            Self::PassedPawns => "passed-pawns",
            Self::IsolatedPawns => "isolated-pawns",
            Self::DoubledPawns => "doubled-pawns",
            Self::Mobility => "mobility",
            Self::KingSafety => "king-safety",
        }
    }
}

/// The parameters of [`ClassicalEvaluator`], in centipawns. Penalties are
/// negative.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassicalWeights {
    /// Piece values, the same in both phases.
    pub material: MaterialValues,
    /// Bonus by piece type and square, from White's point of view with
    /// `A1 = 0`. Black uses the vertically mirrored square.
    pub piece_squares: [[Tapered; 64]; 6],
    /// Bonus for two or more bishops.
    pub bishop_pair: Tapered,
    /// Bonus for a passed pawn by its rank, counted from its own side.
    pub passed_pawn: [Tapered; 8],
    /// Penalty for each isolated pawn.
    pub isolated_pawn: Tapered,
    /// Penalty for each pawn beyond the first on a file.
    pub doubled_pawn: Tapered,
    /// Value by piece type of each reachable square beyond
    /// [`mobility_baseline`](Self::mobility_baseline).
    pub mobility: [Tapered; 6],
    /// The number of reachable squares by piece type that is worth nothing.
    pub mobility_baseline: [i32; 6],
    /// Penalty for each file next to or at the king without a pawn on the two
    /// ranks in front of it.
    pub missing_shield_pawn: Tapered,
    /// Weight by piece type of an enemy piece attacking the king's
    /// surroundings.
    pub king_attack_units: [i32; 6],
    /// Penalty by the sum of the weights of all such attackers, applied in the
    /// middlegame. The last entry is used for larger sums.
    pub king_attack_penalty: [i32; 16],
}

impl Default for ClassicalWeights {
    fn default() -> Self {
        Self {
            material: MaterialValues::CONVENTIONAL,
            piece_squares: PIECE_SQUARES,
            bishop_pair: Tapered::new(25, 45),
            passed_pawn: [
                Tapered::new(0, 0),
                Tapered::new(0, 8),
                Tapered::new(4, 14),
                Tapered::new(10, 28),
                Tapered::new(22, 50),
                Tapered::new(44, 85),
                Tapered::new(75, 140),
                Tapered::new(0, 0),
            ],
            isolated_pawn: Tapered::new(-12, -16),
            doubled_pawn: Tapered::new(-9, -20),
            mobility: [
                Tapered::new(0, 0),
                Tapered::new(4, 4),
                Tapered::new(4, 4),
                Tapered::new(2, 4),
                Tapered::new(1, 2),
                Tapered::new(0, 0),
            ],
            mobility_baseline: [0, 4, 6, 7, 13, 0],
            missing_shield_pawn: Tapered::new(-14, 0),
            king_attack_units: [0, 2, 2, 3, 5, 0],
            // Grows quadratically: attackers matter most in combination.
            king_attack_penalty: [
                0, 0, -3, -7, -12, -18, -26, -36, -47, -59, -73, -88, -105, -123, -142, -160,
            ],
        }
    }
}

/// The piece-square bonuses.
///
/// They are given by formulas instead of tables of literals, which documents
/// the idea behind each and guarantees left-right symmetry. `center` runs from
/// 0 in the corners to 6 on the four central squares.
const PIECE_SQUARES: [[Tapered; 64]; 6] = {
    // Distance from the edge along one axis.
    const INWARD: [i32; 8] = [0, 1, 2, 3, 3, 2, 1, 0];
    const PAWN_ADVANCE: [Tapered; 8] = [
        Tapered::new(0, 0),
        Tapered::new(0, 0),
        Tapered::new(2, 4),
        Tapered::new(6, 10),
        Tapered::new(14, 20),
        Tapered::new(24, 36),
        Tapered::new(40, 60),
        Tapered::new(0, 0),
    ];

    let mut table = [[Tapered::new(0, 0); 64]; 6];
    let mut square = 0;
    while square < 64 {
        let rank = square / 8;
        let file = INWARD[square % 8];
        let center = file + INWARD[rank];

        // Pawns gain space by advancing, above all in the center.
        let advance = PAWN_ADVANCE[rank];
        let central = if rank >= 2 && rank < 7 {
            file * file * 2
        } else {
            0
        };
        table[0][square] = Tapered::new(advance.middlegame + central, advance.endgame);
        // Knights need the center most, since they are slow and short-ranged.
        table[1][square] = Tapered::new(center * 9 - 32, center * 7 - 26);
        // Bishops like central squares and off the back rank.
        let developed = if rank == 0 { -8 } else { 0 };
        table[2][square] = Tapered::new(center * 4 - 12 + developed, center * 3 - 9);
        // Rooks belong on central files and on the seventh rank.
        let seventh = if rank == 6 { 16 } else { 0 };
        table[3][square] = Tapered::new(file * 3 - 4 + seventh, seventh);
        // Queens are indifferent early and centralize late.
        table[4][square] = Tapered::new(center - 3, center * 5 - 15);
        // Kings hide in a corner early and centralize late.
        table[5][square] = Tapered::new(24 - file * 10 - rank as i32 * 16, center * 9 - 27);
        square += 1;
    }
    table
};

/// `PASSED_MASKS[color][square]` holds the squares from which an enemy pawn
/// would stop a pawn of `color`: everything ahead on its own and both
/// neighboring files.
static PASSED_MASKS: [[Bitboard; 64]; 2] = {
    let mut masks = [[Bitboard::EMPTY; 64]; 2];
    let mut square = 0;
    while square < 64 {
        let rank = square as u32 / 8;
        let files = File::ALL[square % 8];
        let files = neighbors(files).bits() | Bitboard::file(files).bits();
        // Rank 7 has nothing ahead; a shift by 64 bits would overflow.
        let above = if rank == 7 { 0 } else { !0 << ((rank + 1) * 8) };
        let below = (1 << (rank * 8)) - 1;
        masks[0][square] = Bitboard::from_bits(files & above);
        masks[1][square] = Bitboard::from_bits(files & below);
        square += 1;
    }
    masks
};

/// Returns the files next to a file.
const fn neighbors(file: File) -> Bitboard {
    let bits = Bitboard::file(file).bits();
    let not_a = !Bitboard::file(File::A).bits();
    let not_h = !Bitboard::file(File::H).bits();
    Bitboard::from_bits((bits & not_a) >> 1 | (bits & not_h) << 1)
}

/// Returns every square attacked by a set of pawns.
#[inline]
fn all_pawn_attacks(pawns: Bitboard, color: Color) -> Bitboard {
    let west = (pawns - Bitboard::file(File::A)).bits();
    let east = (pawns - Bitboard::file(File::H)).bits();
    Bitboard::from_bits(match color {
        Color::White => west << 7 | east << 9,
        Color::Black => west >> 9 | east >> 7,
    })
}

/// Returns a square's index as seen by `color`.
#[inline]
const fn relative(square: Square, color: Color) -> usize {
    match color {
        Color::White => square.index(),
        Color::Black => square.index() ^ 56,
    }
}

/// Returns the game phase: 24 with all pieces on the board, 0 with none.
/// Promotions cannot push it above 24.
#[inline]
fn phase(position: &Position) -> i32 {
    let total: i32 = PieceType::ALL
        .iter()
        .map(|&piece| PHASE_WEIGHTS[piece.index()] * position.pieces_of_type(piece).count() as i32)
        .sum();
    total.min(FULL_PHASE)
}

/// A handcrafted evaluation built from independent, configurable terms.
///
/// Each term is computed for White minus Black as a [`Tapered`] pair and
/// interpolated by the game phase. The evaluation is the sum of the enabled
/// terms, negated if Black is to move.
///
/// It is symmetric: swapping colors and mirroring the board vertically leaves
/// it unchanged, and so does mirroring it horizontally.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassicalEvaluator {
    /// The parameters of all terms.
    pub weights: ClassicalWeights,
    enabled: [bool; Term::ALL.len()],
}

impl Default for ClassicalEvaluator {
    fn default() -> Self {
        Self {
            weights: ClassicalWeights::default(),
            enabled: [true; Term::ALL.len()],
        }
    }
}

impl ClassicalEvaluator {
    /// Creates an evaluator using only the given terms.
    pub fn with_terms(terms: &[Term]) -> Self {
        let mut evaluator = Self {
            enabled: [false; Term::ALL.len()],
            ..Self::default()
        };
        for &term in terms {
            evaluator.set_enabled(term, true);
        }
        evaluator
    }

    /// Enables or disables a term.
    pub fn set_enabled(&mut self, term: Term, enabled: bool) {
        self.enabled[term as usize] = enabled;
    }

    /// Returns whether a term is enabled.
    pub fn is_enabled(&self, term: Term) -> bool {
        self.enabled[term as usize]
    }

    /// Computes every enabled term separately. Disabled terms are zero.
    ///
    /// [`evaluate`](Evaluator::evaluate) is defined as the total of this
    /// breakdown, so the two always agree.
    #[inline]
    pub fn breakdown(&self, position: &Position) -> EvaluationBreakdown {
        let mut terms = [Tapered::default(); Term::ALL.len()];
        for (term, value) in Term::ALL.into_iter().zip(&mut terms) {
            if self.is_enabled(term) {
                *value = self.term(term, position, Color::White)
                    - self.term(term, position, Color::Black);
            }
        }
        EvaluationBreakdown {
            terms,
            phase: phase(position),
            side_to_move: position.side_to_move(),
        }
    }

    /// Computes one term for one side.
    #[inline]
    fn term(&self, term: Term, position: &Position, us: Color) -> Tapered {
        match term {
            Term::Material => self.material(position, us),
            Term::PieceSquares => self.piece_squares(position, us),
            Term::BishopPair => self.bishop_pair(position, us),
            Term::PassedPawns => self.passed_pawns(position, us),
            Term::IsolatedPawns => self.isolated_pawns(position, us),
            Term::DoubledPawns => self.doubled_pawns(position, us),
            Term::Mobility => self.mobility(position, us),
            Term::KingSafety => self.king_safety(position, us),
        }
    }

    fn material(&self, position: &Position, us: Color) -> Tapered {
        // Computed as a balance, so all of it is attributed to White.
        match us {
            Color::White => {
                let balance = self.weights.material.balance(position);
                Tapered::new(balance, balance)
            }
            Color::Black => Tapered::default(),
        }
    }

    fn piece_squares(&self, position: &Position, us: Color) -> Tapered {
        let mut total = Tapered::default();
        for piece in PieceType::ALL {
            let table = &self.weights.piece_squares[piece.index()];
            for square in position.pieces(us, piece) {
                total += table[relative(square, us)];
            }
        }
        total
    }

    fn bishop_pair(&self, position: &Position, us: Color) -> Tapered {
        if position.pieces(us, PieceType::Bishop).has_multiple() {
            self.weights.bishop_pair
        } else {
            Tapered::default()
        }
    }

    /// Only the foremost of several pawns on a file counts as passed.
    fn passed_pawns(&self, position: &Position, us: Color) -> Tapered {
        let own = position.pieces(us, PieceType::Pawn);
        let enemy = position.pieces(!us, PieceType::Pawn);
        let mut total = Tapered::default();
        for square in own {
            let ahead = PASSED_MASKS[us.index()][square.index()];
            let stopped = !(ahead & enemy).is_empty();
            let blocked_by_own = !(ahead & own & Bitboard::file(square.file())).is_empty();
            if !stopped && !blocked_by_own {
                total += self.weights.passed_pawn[relative(square, us) / 8];
            }
        }
        total
    }

    fn isolated_pawns(&self, position: &Position, us: Color) -> Tapered {
        let own = position.pieces(us, PieceType::Pawn);
        let count = own
            .into_iter()
            .filter(|square| (neighbors(square.file()) & own).is_empty())
            .count();
        self.weights.isolated_pawn * count as i32
    }

    fn doubled_pawns(&self, position: &Position, us: Color) -> Tapered {
        let own = position.pieces(us, PieceType::Pawn);
        let extra: usize = File::ALL
            .iter()
            .map(|&file| (own & Bitboard::file(file)).count().saturating_sub(1))
            .sum();
        self.weights.doubled_pawn * extra as i32
    }

    /// Counts attacked squares that hold no own piece and are not covered by an
    /// enemy pawn. Pins are ignored.
    fn mobility(&self, position: &Position, us: Color) -> Tapered {
        let enemy_pawns = position.pieces(!us, PieceType::Pawn);
        let available = !(position.occupied_by(us) | all_pawn_attacks(enemy_pawns, !us));
        let mut total = Tapered::default();
        for_each_piece_attack(position, us, |piece, attacks| {
            let reachable = (attacks & available).count() as i32;
            let index = piece.index();
            total +=
                self.weights.mobility[index] * (reachable - self.weights.mobility_baseline[index]);
        });
        total
    }

    fn king_safety(&self, position: &Position, us: Color) -> Tapered {
        let king = position.king_square(us);
        let own_pawns = position.pieces(us, PieceType::Pawn);

        // The two ranks in front of the king.
        let row = 0xff_u64 << (king.index() / 8 * 8);
        let front = Bitboard::from_bits(match us {
            Color::White => row << 8 | row << 16,
            Color::Black => row >> 8 | row >> 16,
        });
        let shield = own_pawns & front;
        let near = neighbors(king.file()) | Bitboard::file(king.file());
        let missing = File::ALL
            .iter()
            .map(|&file| Bitboard::file(file))
            .filter(|&file| !(file & near).is_empty() && (file & shield).is_empty())
            .count();

        let zone = king_attacks(king) | king.into();
        let mut units = 0;
        for_each_piece_attack(position, !us, |piece, attacks| {
            if !(attacks & zone).is_empty() {
                units += self.weights.king_attack_units[piece.index()];
            }
        });
        let penalties = &self.weights.king_attack_penalty;
        let index = (units.max(0) as usize).min(penalties.len() - 1);

        let mut total = self.weights.missing_shield_pawn * missing as i32;
        total += Tapered::new(penalties[index], 0);
        total
    }
}

/// Calls `visit` with the attack set of every knight, bishop, rook, and queen
/// of one side.
#[inline]
fn for_each_piece_attack(
    position: &Position,
    color: Color,
    mut visit: impl FnMut(PieceType, Bitboard),
) {
    let occupied = position.occupied();
    for square in position.pieces(color, PieceType::Knight) {
        visit(PieceType::Knight, knight_attacks(square));
    }
    for square in position.pieces(color, PieceType::Bishop) {
        visit(PieceType::Bishop, bishop_attacks(square, occupied));
    }
    for square in position.pieces(color, PieceType::Rook) {
        visit(PieceType::Rook, rook_attacks(square, occupied));
    }
    for square in position.pieces(color, PieceType::Queen) {
        let attacks = bishop_attacks(square, occupied) | rook_attacks(square, occupied);
        visit(PieceType::Queen, attacks);
    }
}

impl Evaluator for ClassicalEvaluator {
    #[inline]
    fn evaluate(&self, position: &Position) -> Score {
        self.breakdown(position).score()
    }
}

/// Lists the enabled terms. Weights are only marked as modified, not listed.
impl fmt::Display for ClassicalEvaluator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("classical(")?;
        let mut separator = "";
        for term in Term::ALL.into_iter().filter(|&term| self.is_enabled(term)) {
            write!(f, "{separator}{}", term.name())?;
            separator = " ";
        }
        if self.weights != ClassicalWeights::default() {
            write!(f, "{separator}custom-weights")?;
        }
        f.write_str(")")
    }
}

/// The contribution of each [`Term`] to one classical evaluation.
///
/// Contributions are in centipawns from **White's** point of view, already
/// interpolated for the game phase, and add up exactly to
/// [`total`](Self::total).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvaluationBreakdown {
    terms: [Tapered; Term::ALL.len()],
    phase: i32,
    side_to_move: Color,
}

impl EvaluationBreakdown {
    /// Returns a term's contribution from White's point of view.
    #[inline]
    pub fn get(&self, term: Term) -> i32 {
        self.tapered(term).interpolate(self.phase)
    }

    /// Returns a term before interpolation, from White's point of view.
    #[inline]
    pub fn tapered(&self, term: Term) -> Tapered {
        self.terms[term as usize]
    }

    /// Returns the game phase, from 0 (only pawns) to 24 (all pieces).
    pub fn phase(&self) -> i32 {
        self.phase
    }

    /// Returns the sum of all terms from White's point of view.
    #[inline]
    pub fn total(&self) -> i32 {
        Term::ALL.into_iter().map(|term| self.get(term)).sum()
    }

    /// Returns the evaluation for the side to move.
    #[inline]
    pub fn score(&self) -> Score {
        let total = self.total();
        Score::centipawns(match self.side_to_move {
            Color::White => total,
            Color::Black => -total,
        })
    }
}

/// Renders a table from White's point of view.
impl fmt::Display for EvaluationBreakdown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for term in Term::ALL {
            writeln!(f, "{:<16}{:>+6} cp", term.name(), self.get(term))?;
        }
        write!(f, "{:<16}{:>+6} cp", "total", self.total())
    }
}
