//! An independent, slow definition of the tensor contract. It works on FEN text
//! instead of the structures of the crate.
#![allow(dead_code)] // Each test binary uses a different subset.

use rinchess_core::{DrawClaim, Game, Square};
use rinchess_rl::encode::Perspective;
use rinchess_rl::episode::DrawPolicy;

/// Starts that together contain all special moves, for both players.
pub const STARTS: [(&str, &str); 14] = [
    ("", ""),
    ("", "e2e4 c7c5 e4e5 d7d5"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ""),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", ""),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "",
    ),
    // Capturing en passant would expose the king along the rank.
    ("8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1", ""),
    // The target exists, but nothing can capture.
    ("4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1", ""),
    ("n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1", ""),
    ("n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1", ""),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", ""),
    ("4k3/8/8/8/8/8/8/R3K3 w Q - 90 70", ""),
    ("4k3/8/8/8/8/8/8/R3K3 b Q - 97 70", ""),
    ("", "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6"),
    ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 95 80", ""),
];

/// Reverses the ranks of a square in text and leaves the file.
pub fn flip(square: &str) -> String {
    let rank = square.as_bytes()[1] - b'0';
    format!("{}{}", &square[..1], 9 - rank)
}

pub fn index(square: &str) -> u8 {
    let bytes = square.as_bytes();
    (bytes[1] - b'1') * 8 + bytes[0] - b'a'
}

/// Encodes the board of a FEN.
pub fn board(fen: &str, is_flipped: bool) -> Vec<u8> {
    let placement = fen.split(' ').next().unwrap();
    let mut ranks: Vec<String> = placement.split('/').map(str::to_owned).collect();
    // A FEN begins with the eighth rank and an index with the first.
    if !is_flipped {
        ranks.reverse();
    }
    let mut squares = Vec::new();
    for letter in ranks.concat().chars() {
        if let Some(count) = letter.to_digit(10) {
            squares.extend(std::iter::repeat_n(0, count as usize));
            continue;
        }
        let letter = match (is_flipped, letter.is_ascii_uppercase()) {
            (false, _) => letter,
            (true, true) => letter.to_ascii_lowercase(),
            (true, false) => letter.to_ascii_uppercase(),
        };
        squares.push(1 + "PNBRQKpnbrqk".find(letter).unwrap() as u8);
    }
    squares
}

/// Encodes the context of the current position.
pub fn context(game: &Game, repetitions: usize, perspective: Perspective) -> Vec<i32> {
    let fen = game.position().to_fen();
    let fields: Vec<&str> = fen.split(' ').collect();
    let is_black = fields[1] == "b";
    let is_flipped = is_black && perspective == Perspective::Actor;
    let mut rights = ["K", "Q", "k", "q"].map(|right| i32::from(fields[2].contains(right)));
    if is_flipped {
        rights.rotate_left(2);
    }
    let target = match fields[3] {
        "-" => 64,
        square if is_flipped => index(&flip(square)),
        square => index(square),
    };
    let captures_en_passant = game.position().legal_moves().iter().any(|mv| {
        mv.to_string()[2..] == *fields[3] && {
            let from = mv.from();
            let piece = game.position().piece_at(from).unwrap();
            piece.to_char().eq_ignore_ascii_case(&'p') && from.file() != mv.to().file()
        }
    });
    let is_over = game.termination().is_some();
    let clock: i32 = fields[4].parse().unwrap();
    let mut context = vec![i32::from(is_black)];
    context.extend(rights);
    context.extend([
        i32::from(target),
        i32::from(captures_en_passant),
        clock,
        repetitions as i32,
        i32::from(!is_over && repetitions >= 3),
        i32::from(!is_over && clock >= 100),
    ]);
    context
}

/// Lists all actions as `[kind, rule, from, to, promotion]`, sorted, each with
/// its absolute description.
pub fn actions(
    game: &Game,
    policy: DrawPolicy,
    perspective: Perspective,
) -> Vec<([u8; 5], String)> {
    if game.termination().is_some() {
        return Vec::new();
    }
    let position = game.position();
    let is_flipped = position.to_fen().contains(" b ") && perspective == Perspective::Actor;
    let encode = |text: &str| {
        let square = |square: &str| {
            index(&if is_flipped {
                flip(square)
            } else {
                square.to_owned()
            })
        };
        let promotion = text
            .get(4..)
            .filter(|piece| !piece.is_empty())
            .map_or(0, |piece| 1 + "nbrq".find(piece).unwrap() as u8);
        [square(&text[..2]), square(&text[2..4]), promotion]
    };
    let mut list = Vec::new();
    let claims = [
        (1, "threefold-repetition", DrawClaim::ThreefoldRepetition),
        (2, "fifty-move-rule", DrawClaim::FiftyMoveRule),
    ];
    for &mv in &position.legal_moves() {
        let [from, to, promotion] = encode(&mv.to_string());
        list.push(([1, 0, from, to, promotion], mv.to_string()));
        if policy == DrawPolicy::ExplicitClaim {
            for (rule, name, claim) in claims {
                if game.can_claim_draw_with(claim, mv) {
                    list.push(([3, rule, from, to, promotion], format!("claim:{name}:{mv}")));
                }
            }
        }
    }
    if policy == DrawPolicy::ExplicitClaim {
        for (rule, name, claim) in claims {
            if game.can_claim_draw(claim) {
                list.push(([2, rule, 64, 64, 0], format!("claim:{name}")));
            }
        }
    }
    list.sort();
    list
}

/// Finds the attacks in a position with the attack queries of the core. Pairs are
/// indexed as the player at the bottom sees them.
pub fn attacks(game: &Game, is_flipped: bool) -> Vec<bool> {
    let position = game.position();
    let place = |square: Square| {
        if is_flipped {
            square.index() ^ 56
        } else {
            square.index()
        }
    };
    let mut table = vec![false; 64 * 64];
    for target in Square::ALL {
        for color in rinchess_core::Color::ALL {
            for source in position.attackers_to(target, color) {
                table[place(source) * 64 + place(target)] = true;
            }
        }
    }
    table
}

/// Counts pieces between squares by walking from one to the other.
pub fn between(pieces: &[u8]) -> Vec<u8> {
    let mut table = Vec::new();
    for source in 0..64_i32 {
        for target in 0..64_i32 {
            let (file, rank) = (target % 8 - source % 8, target / 8 - source / 8);
            if source == target || !(file == 0 || rank == 0 || file.abs() == rank.abs()) {
                table.push(7);
                continue;
            }
            let step = rank.signum() * 8 + file.signum();
            let mut square = source + step;
            let mut count = 0;
            while square != target {
                count += u8::from(pieces[square as usize] != 0);
                square += step;
            }
            table.push(count);
        }
    }
    table
}
