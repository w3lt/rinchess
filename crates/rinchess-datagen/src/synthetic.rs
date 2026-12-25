//! Constructed endgames.
//!
//! Pieces are placed at random until the position is valid, not over, and has a
//! legal last move by structure: the player who just moved is not in check. No
//! position is claimed to be reachable from the initial one, and nothing says
//! who should win.

use crate::config::DatasetConfig;
use crate::{Attempt, Candidate, split_of};
use rinchess_core::{Game, Position};
use rinchess_rl::dataset::is_start;
use rinchess_rl::digest::content_id;
use rinchess_rl::encode::board;
use rinchess_rl::rng::Rng;
use serde::{Deserialize, Serialize};

/// A combination of pieces, named after those of the first side and then those of
/// the second.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[allow(missing_docs)]
pub enum Endgame {
    KQK,
    KRK,
    KPK,
    KBNK,
    KRKP,
    KRPKR,
}

impl Endgame {
    /// All kinds.
    pub const ALL: [Self; 6] = [
        Self::KQK,
        Self::KRK,
        Self::KPK,
        Self::KBNK,
        Self::KRKP,
        Self::KRPKR,
    ];

    /// Returns the name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::KQK => "KQK",
            Self::KRK => "KRK",
            Self::KPK => "KPK",
            Self::KBNK => "KBNK",
            Self::KRKP => "KRKP",
            Self::KRPKR => "KRPKR",
        }
    }

    /// Returns the pieces of both sides.
    pub const fn pieces(self) -> [&'static str; 2] {
        match self {
            Self::KQK => ["KQ", "K"],
            Self::KRK => ["KR", "K"],
            Self::KPK => ["KP", "K"],
            Self::KBNK => ["KBN", "K"],
            Self::KRKP => ["KR", "KP"],
            Self::KRPKR => ["KRP", "KR"],
        }
    }
}

/// Constructs one endgame. The kind follows from the number, so all kinds are
/// equally frequent before duplicates are removed.
pub fn attempt(config: &DatasetConfig, number: u64) -> Attempt {
    let kinds = &config.synthetic.endgames;
    let endgame = kinds[(number % kinds.len() as u64) as usize];
    let mut rng = Rng::for_item(config.seed, "synthetic", number);
    let mut attempt = Attempt::default();
    for _ in 0..config.synthetic.max_attempts {
        match place(endgame, &mut rng) {
            Ok(position) => {
                let group = format!("position:{}", class(&position));
                attempt.candidate = Some(Candidate {
                    fen: Some(position.to_fen()),
                    moves: Vec::new(),
                    plies: vec![0],
                    split: split_of(config.seed, &group, &config.split),
                    group,
                    category: Some(endgame.name().to_owned()),
                    generator: None,
                });
                return attempt;
            }
            Err(reason) => *attempt.rejections.entry(reason.to_owned()).or_default() += 1,
        }
    }
    *attempt
        .rejections
        .entry(format!("gave-up-{}", endgame.name()))
        .or_default() += 1;
    attempt
}

/// Places the pieces once.
fn place(endgame: Endgame, rng: &mut Rng) -> Result<Position, &'static str> {
    let mut squares: Vec<usize> = (0..64).collect();
    rng.shuffle(&mut squares);
    let is_swapped = rng.below(2) == 1;
    let mut pieces = [' '; 64];
    let [strong, weak] = endgame.pieces();
    let mut places = squares.into_iter();
    for (letters, is_white) in [(strong, !is_swapped), (weak, is_swapped)] {
        for letter in letters.chars() {
            let square = places.next().expect("there are at most seven pieces");
            if letter == 'P' && !(8..56).contains(&square) {
                return Err("pawn-on-last-rank");
            }
            pieces[square] = if is_white {
                letter
            } else {
                letter.to_ascii_lowercase()
            };
        }
    }
    let mut fen = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for piece in &pieces[rank * 8..rank * 8 + 8] {
            if *piece == ' ' {
                empty += 1;
                continue;
            }
            if empty > 0 {
                fen += &empty.to_string();
                empty = 0;
            }
            fen.push(*piece);
        }
        if empty > 0 {
            fen += &empty.to_string();
        }
        if rank > 0 {
            fen.push('/');
        }
    }
    // No rights, target, or history are invented.
    fen += if rng.below(2) == 0 { " w" } else { " b" };
    fen += " - - 0 1";
    // The core rejects touching kings and a check against the player who just
    // moved.
    let position = Position::from_fen(&fen).map_err(|_| "impossible-check")?;
    if position.has_dead_material() {
        return Err("dead-material");
    }
    if !is_start(&Game::from_position(position.clone())) {
        return Err("already-over");
    }
    Ok(position)
}

/// Identifies a position up to exchanging the colors and reflecting the files,
/// neither of which changes the game without castling.
fn class(position: &Position) -> String {
    let absolute = board(position);
    let is_black = position.side_to_move() == rinchess_core::Color::Black;
    let as_actor: Vec<u8> = (0..64)
        .map(|square| match (is_black, absolute[square]) {
            (false, code) => code,
            (true, _) => match absolute[square ^ 56] {
                0 => 0,
                code @ 1..=6 => code + 6,
                code => code - 6,
            },
        })
        .collect();
    let reflected: Vec<u8> = (0..64).map(|square| as_actor[square ^ 7]).collect();
    let text =
        |codes: &[u8]| -> String { codes.iter().map(|&code| char::from(b'a' + code)).collect() };
    content_id(&text(&as_actor).min(text(&reflected)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equivalent_positions_have_the_same_class() {
        let class = |fen: &str| class(&Position::from_fen(fen).unwrap());
        let original = class("8/8/8/3k4/8/1P6/8/4K3 w - - 0 1");
        assert_eq!(class("4k3/8/1p6/8/3K4/8/8/8 b - - 0 1"), original);
        assert_eq!(class("8/8/8/4k3/8/6P1/8/3K4 w - - 0 1"), original);
        assert_ne!(class("8/8/8/3k4/8/1P6/8/4K3 b - - 0 1"), original);
        assert_ne!(class("8/8/8/3k4/1P6/8/8/4K3 w - - 0 1"), original);
    }

    #[test]
    fn endgames_have_their_pieces_and_no_invented_state() {
        let mut turns = [0; 2];
        for number in 0..300 {
            let endgame = Endgame::ALL[number % 6];
            let mut rng = Rng::new(number as u64);
            let Ok(position) = place(endgame, &mut rng) else {
                continue;
            };
            let fen = position.to_fen();
            assert!(fen.ends_with(" - - 0 1"), "{fen}");
            let mut sides = [String::new(), String::new()];
            for letter in fen.split(' ').next().unwrap().chars() {
                if letter.is_ascii_alphabetic() {
                    let side = usize::from(letter.is_ascii_lowercase());
                    sides[side].push(letter.to_ascii_uppercase());
                }
            }
            let sort = |text: &str| {
                let mut letters: Vec<char> = text.chars().collect();
                letters.sort_unstable();
                letters
            };
            let found = [sort(&sides[0]), sort(&sides[1])];
            let expected = endgame.pieces().map(sort);
            assert!(
                found == expected || found == [expected[1].clone(), expected[0].clone()],
                "{fen}"
            );
            turns[position.side_to_move().index()] += 1;
        }
        assert!(turns.iter().all(|&count| count > 50), "{turns:?}");
    }
}
