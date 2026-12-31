//! The rules of an episode as arguments.

use super::errors::value_error;
use pyo3::prelude::*;
use rinchess_rl::encode::Perspective;
use rinchess_rl::episode::{DrawPolicy, EpisodeRules};

pub(super) fn parse_policy(name: &str) -> PyResult<DrawPolicy> {
    match name {
        "auto" => Ok(DrawPolicy::AutoClaim),
        "explicit" => Ok(DrawPolicy::ExplicitClaim),
        _ => Err(value_error("draw_policy must be 'auto' or 'explicit'")),
    }
}

pub(super) fn parse_perspective(name: &str) -> PyResult<Perspective> {
    match name {
        "actor" => Ok(Perspective::Actor),
        "absolute" => Ok(Perspective::Absolute),
        _ => Err(value_error("perspective must be 'actor' or 'absolute'")),
    }
}

/// The rules of an episode and how its players see it.
#[derive(FromPyObject)]
pub(super) struct Rules(String, u32, String);

impl Rules {
    pub(super) fn parse(&self) -> PyResult<(EpisodeRules, Perspective)> {
        let rules = EpisodeRules {
            draw_policy: parse_policy(&self.0)?,
            max_plies: Some(self.1),
        };
        Ok((rules, parse_perspective(&self.2)?))
    }
}
