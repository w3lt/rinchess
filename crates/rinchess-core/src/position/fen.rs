//! FEN parsing and serialization.

use super::{Parts, Position};
use crate::{CastlingRights, CastlingSide, Color, FenError, File, Piece, Rank, Square};
use std::fmt::Write;
use std::str::FromStr;

impl Position {
    /// Parses a position from Forsyth-Edwards Notation.
    ///
    /// All six fields are required. They may be separated by any amount of
    /// ASCII whitespace, and castling letters may appear in any order.
    /// Counters may take any `u32` value, except that the full move number
    /// starts at 1.
    ///
    /// # Extent of validation
    ///
    /// Positions violating the invariants listed on [`Position`] are rejected.
    /// This guarantees that every operation on the result is well defined. It
    /// does *not* establish that the position is reachable from the starting
    /// position. For example, impossible pawn structures, impossible
    /// combinations of checking pieces, and counters inconsistent with each
    /// other or with the en passant target are accepted.
    ///
    /// # Errors
    ///
    /// Returns a [`FenError`] describing the first problem found.
    pub fn from_fen(fen: &str) -> Result<Self, FenError> {
        let mut fields = fen.split_ascii_whitespace();
        let (
            Some(board),
            Some(side),
            Some(castling),
            Some(en_passant),
            Some(halfmoves),
            Some(fullmoves),
            None,
        ) = (
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
        )
        else {
            return Err(FenError::WrongFieldCount(
                fen.split_ascii_whitespace().count(),
            ));
        };

        let parts = Parts {
            board: parse_board(board)?,
            side_to_move: match side {
                "w" => Color::White,
                "b" => Color::Black,
                _ => return Err(FenError::InvalidSideToMove),
            },
            castling_rights: parse_castling(castling)?,
            en_passant: match en_passant {
                "-" => None,
                name => Some(name.parse().map_err(|_| FenError::InvalidEnPassantField)?),
            },
            halfmove_clock: parse_number(halfmoves).ok_or(FenError::InvalidHalfmoveClock)?,
            fullmove_number: parse_number(fullmoves)
                .filter(|&number| number > 0)
                .ok_or(FenError::InvalidFullmoveNumber)?,
        };
        Self::from_parts(parts).map_err(FenError::InvalidPosition)
    }

    /// Serializes the position in Forsyth-Edwards Notation.
    ///
    /// The en passant field follows the FEN standard: it names the square
    /// passed over by every double pawn push, even if no capture is possible.
    pub fn to_fen(&self) -> String {
        let mut fen = String::with_capacity(90);
        for rank in Rank::ALL.into_iter().rev() {
            let mut empty = 0;
            for file in File::ALL {
                match self.piece_at(Square::new(file, rank)) {
                    Some(piece) => {
                        push_empty(&mut fen, empty);
                        empty = 0;
                        fen.push(piece.to_char());
                    }
                    None => empty += 1,
                }
            }
            push_empty(&mut fen, empty);
            if rank != Rank::First {
                fen.push('/');
            }
        }
        let side = match self.side_to_move {
            Color::White => 'w',
            Color::Black => 'b',
        };
        // Writing to a `String` cannot fail.
        let _ = write!(fen, " {side} {} ", self.castling_rights);
        let _ = match self.en_passant {
            Some(target) => write!(fen, "{target}"),
            None => write!(fen, "-"),
        };
        let _ = write!(fen, " {} {}", self.halfmove_clock, self.fullmove_number);
        fen
    }
}

impl FromStr for Position {
    type Err = FenError;

    fn from_str(fen: &str) -> Result<Self, FenError> {
        Self::from_fen(fen)
    }
}

/// Appends a run of empty squares, if there is one.
fn push_empty(fen: &mut String, count: u8) {
    if count > 0 {
        fen.push(char::from(b'0' + count));
    }
}

fn parse_board(field: &str) -> Result<[Option<Piece>; 64], FenError> {
    let rank_count = field.split('/').count();
    if rank_count != 8 {
        return Err(FenError::WrongRankCount(rank_count));
    }
    let mut board = [None; 64];
    for (text, rank) in field.split('/').zip(Rank::ALL.into_iter().rev()) {
        let mut file = 0;
        let mut after_digit = false;
        for letter in text.chars() {
            if let '1'..='8' = letter {
                if after_digit {
                    return Err(FenError::AdjacentDigits(rank));
                }
                after_digit = true;
                file += letter as usize - '0' as usize;
            } else {
                let piece =
                    Piece::from_char(letter).ok_or(FenError::InvalidBoardCharacter(letter))?;
                let target = File::from_index(file).ok_or(FenError::WrongRankLength(rank))?;
                board[Square::new(target, rank).index()] = Some(piece);
                after_digit = false;
                file += 1;
            }
        }
        if file != 8 {
            return Err(FenError::WrongRankLength(rank));
        }
    }
    Ok(board)
}

fn parse_castling(field: &str) -> Result<CastlingRights, FenError> {
    let mut rights = CastlingRights::NONE;
    if field == "-" {
        return Ok(rights);
    }
    for letter in field.chars() {
        let (color, side) = match letter {
            'K' => (Color::White, CastlingSide::Kingside),
            'Q' => (Color::White, CastlingSide::Queenside),
            'k' => (Color::Black, CastlingSide::Kingside),
            'q' => (Color::Black, CastlingSide::Queenside),
            _ => return Err(FenError::InvalidCastlingField),
        };
        if rights.has(color, side) {
            return Err(FenError::InvalidCastlingField);
        }
        rights = rights.with(color, side);
    }
    Ok(rights)
}

/// Parses an unsigned number. Unlike `u32::from_str`, rejects a leading `+`.
fn parse_number(field: &str) -> Option<u32> {
    if field.starts_with('+') {
        return None;
    }
    field.parse().ok()
}
