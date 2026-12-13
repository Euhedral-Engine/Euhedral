//! The raw-text word prompt, generator `euhedral-words-v1`.
//!
//! The text is a space-separated sequence of words drawn from [`WORDS`] by `SplittableRandom(seed)`. The longest word
//! prefix whose token count does not exceed the target is kept; single punctuation suffixes are then tried to reach the
//! target exactly. The count is the one the session itself takes (model special tokens included), so it may stay below
//! the target when no suffix fits. Prompts are not chat-templated.

use crate::TokenizerError;

use super::{Built, PromptError};
use euhedral_inference_runtime::java_random::SplittableRandom;

pub const GENERATOR: &str = "euhedral-words-v1";

/// The seed used unless its configuration names another.
pub const DEFAULT_SEED: u64 = 20_260_925;

pub const WORDS: [&str; 64] = [
    "the",
    "river",
    "carries",
    "stone",
    "across",
    "a",
    "quiet",
    "valley",
    "where",
    "engineers",
    "measure",
    "light",
    "and",
    "time",
    "while",
    "clocks",
    "record",
    "every",
    "small",
    "change",
    "in",
    "pressure",
    "under",
    "bright",
    "northern",
    "sky",
    "people",
    "build",
    "bridges",
    "from",
    "steel",
    "glass",
    "wood",
    "maps",
    "show",
    "old",
    "roads",
    "that",
    "follow",
    "water",
    "toward",
    "distant",
    "cities",
    "markets",
    "sell",
    "bread",
    "salt",
    "copper",
    "tools",
    "children",
    "learn",
    "numbers",
    "letters",
    "songs",
    "winter",
    "brings",
    "snow",
    "summer",
    "harvest",
    "machines",
    "turn",
    "slowly",
    "through",
    "night",
];

const SUFFIXES: [&str; 8] = [".", ",", ";", "!", "?", ":", " .", " ,"];

/// Builds the prompt text for `target_tokens`; `count` is the number of tokens a text encodes to.
pub fn build<C>(target_tokens: usize, seed: u64, mut count: C) -> Result<Built, PromptError>
where
    C: FnMut(&str) -> Result<usize, TokenizerError>,
{
    if target_tokens == 0 {
        return Err(PromptError::ZeroTarget);
    }
    let word_count = target_tokens * 2 + 8;
    let mut random = SplittableRandom::new(seed);
    let mut words = Vec::with_capacity(word_count);
    for _ in 0..word_count {
        // The bound is the list's length, which is positive and fits an int.
        let index = random.next_int_bounded(WORDS.len() as i32).unwrap_or(0);
        words.push(WORDS[index as usize]);
    }

    let mut low = 1;
    let mut high = words.len();
    let shortest = count(&words[..low].join(" "))?;
    if shortest > target_tokens {
        return Err(PromptError::TargetTooSmall {
            target: target_tokens,
            shortest,
        });
    }
    while low < high {
        let middle = (low + high).div_ceil(2);
        if count(&words[..middle].join(" "))? <= target_tokens {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    let mut text = words[..low].join(" ");
    let mut tokens = count(&text)?;
    while tokens < target_tokens {
        let mut extended = None;
        for suffix in SUFFIXES {
            let candidate = format!("{text}{suffix}");
            let candidate_tokens = count(&candidate)?;
            if candidate_tokens > tokens && candidate_tokens <= target_tokens {
                extended = Some((candidate, candidate_tokens));
                break;
            }
        }
        let Some((candidate, candidate_tokens)) = extended else {
            break;
        };
        text = candidate;
        tokens = candidate_tokens;
    }
    Ok(Built { text, tokens })
}

#[cfg(test)]
#[path = "../../tests/unit/prompt/words.rs"]
mod tests;
