//! The answer's grammar as the engine's token constraint: the checker over the model's vocabulary, shared by every
//! request, and the adapter that lets a matcher choose the tokens of one generation.
//!
//! Compiling a grammar is CPU work and runs with no lock held: under the lock a worker looks the grammar up in the
//! checker's cache and copies it; on a miss it compiles on its own (the compiler shares the vocabulary's factory),
//! then takes the lock again to keep the result, or finds that another worker kept the same grammar meanwhile and
//! uses that. The checks run in the planner's own frame on a worker, before the prompt is encoded, and leave the
//! grammar in the cache; the constraint a generation starts from is then a copy of it. A grammar the cache has
//! dropped meanwhile is compiled again, in the frame that opens the generation. Neither runs on a poll path of the
//! server's own.

#[allow(
    clippy::disallowed_types,
    reason = "the cache is shared by workers; the lock covers lookups and copies only, never a compile"
)]
use std::sync::Mutex;
use std::sync::{MutexGuard, PoisonError};

use euhedral_inference_api_protocol::ApiError;
use euhedral_inference_api_protocol::output_grammar::{
    DEFAULT_CACHED_GRAMMARS, GrammarChecker, GrammarCompiler, GrammarKind, GrammarMatcher,
};
use euhedral_inference_engine::generation::{ConstraintError, TokenConstraint};
use euhedral_inference_model::sampling::TokenFilter;

use super::Codec;
use crate::backend::BackendError;

/// A test's hook, called with the text of a grammar about to be compiled.
#[cfg(test)]
type CompileHook = Box<dyn Fn(&str) + Send + Sync>;

/// The checker over the model's vocabulary and the compiler that works beside it.
pub(super) struct Grammars {
    /// The cache of compiled grammars, shared by the workers that plan and open requests. It is held for a lookup, a
    /// copy or an insertion, never across a compile or a call out.
    #[allow(
        clippy::disallowed_types,
        reason = "the cache is shared by workers; the lock covers lookups and copies only, never a compile"
    )]
    cache: Mutex<GrammarChecker>,
    compiler: GrammarCompiler,
    /// Called with the text of each grammar about to be compiled, outside the lock.
    #[cfg(test)]
    before_compile: Option<CompileHook>,
}

impl Grammars {
    /// The checker over the codec's vocabulary as wide as the engine's logits row, or why llguidance refuses it.
    #[allow(
        clippy::disallowed_types,
        clippy::disallowed_methods,
        reason = "the cache is shared by workers; the lock covers lookups and copies only, never a compile"
    )]
    pub(super) fn new(codec: &dyn Codec, vocabulary_size: usize) -> Result<Grammars, String> {
        let bytes = codec.token_bytes(vocabulary_size);
        let checker = GrammarChecker::with_cache_size(&bytes, &codec.end_ids(), DEFAULT_CACHED_GRAMMARS)
            .map_err(|error| error.to_string())?;
        Ok(Grammars {
            compiler: checker.compiler(),
            cache: Mutex::new(checker),
            #[cfg(test)]
            before_compile: None,
        })
    }

    #[allow(
        clippy::disallowed_methods,
        reason = "the cache is shared by workers; the lock covers lookups and copies only, never a compile"
    )]
    fn cache(&self) -> MutexGuard<'_, GrammarChecker> {
        self.cache.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Compiles `text` unless it is cached, and keeps it. The refusal is llguidance's; a fault is the server's.
    fn ensure(&self, kind: GrammarKind, text: &str) -> Result<Result<GrammarMatcher, String>, ApiError> {
        if let Some(matcher) = self.cache().cached(kind, text)? {
            return Ok(Ok(matcher));
        }
        #[cfg(test)]
        if let Some(hook) = &self.before_compile {
            hook(text);
        }
        match self.compiler.compile(kind, text) {
            Ok(compiled) => self.cache().keep(compiled).map(Ok),
            Err(refused) => Ok(Err(refused)),
        }
    }

    /// Whether the Lark grammar compiles; a refusal is llguidance's.
    pub(super) fn check_grammar(&self, grammar: &str) -> Result<(), BackendError> {
        self.check(GrammarKind::Lark, grammar)
    }

    /// Whether the JSON Schema (as llguidance reads it) compiles on its own.
    pub(super) fn check_json_schema(&self, schema: &str) -> Result<(), BackendError> {
        self.check(GrammarKind::JsonSchema, schema)
    }

    fn check(&self, kind: GrammarKind, text: &str) -> Result<(), BackendError> {
        if self.cache().is_cached(kind, text) {
            return Ok(());
        }
        match self.ensure(kind, text) {
            Ok(Ok(_)) => Ok(()),
            Ok(Err(refused)) => Err(BackendError::Unenforceable(refused)),
            Err(error) => Err(BackendError::Failed(error.message)),
        }
    }

    /// A constraint at the start of the grammar.
    pub(super) fn constraint(&self, grammar: &str) -> Result<Box<dyn TokenConstraint>, BackendError> {
        match self.ensure(GrammarKind::Lark, grammar) {
            Ok(Ok(matcher)) => Ok(Box::new(MatcherConstraint(matcher))),
            Ok(Err(refused)) => Err(BackendError::Unenforceable(refused)),
            Err(error) => Err(BackendError::Failed(error.message)),
        }
    }
}

/// A grammar matcher as a token constraint: `prepare` computes the step's mask, which `allows` and `mask_disallowed`
/// read, and `accept` consumes the token.
pub(super) struct MatcherConstraint(pub(super) GrammarMatcher);

impl TokenFilter for MatcherConstraint {
    fn allows(&self, id: u32) -> bool {
        self.0.mask().is_some_and(|words| bit(words, id))
    }

    fn mask_disallowed(&self, row: &mut [f32]) {
        let Some(words) = self.0.mask() else {
            // No mask is no token: a step that was not prepared selects nothing.
            row.fill(f32::NEG_INFINITY);
            return;
        };
        for (word, chunk) in words.iter().zip(row.chunks_mut(32)) {
            if *word == u32::MAX && chunk.len() == 32 {
                continue;
            }
            for (bit, logit) in chunk.iter_mut().enumerate() {
                if word & (1 << bit) == 0 {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }
        // Ids past the mask's last word are not in the vocabulary.
        let covered = words.len() * 32;
        if let Some(rest) = row.get_mut(covered..) {
            rest.fill(f32::NEG_INFINITY);
        }
    }
}

impl TokenConstraint for MatcherConstraint {
    fn prepare(&mut self) -> Result<(), ConstraintError> {
        self.0
            .compute_mask()
            .map(|_| ())
            .map_err(|error| ConstraintError::new(error.to_string()))
    }

    fn accept(&mut self, id: u32) -> Result<(), ConstraintError> {
        self.0
            .consume(id)
            .map_err(|error| ConstraintError::new(error.to_string()))
    }
}

fn bit(words: &[u32], id: u32) -> bool {
    words
        .get((id >> 5) as usize)
        .is_some_and(|word| word & (1 << (id & 31)) != 0)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    clippy::absolute_paths,
    clippy::expect_used,
    reason = "test fixture: the test thread is not a lattice worker; it waits on a channel with a bound"
)]
#[path = "../../tests/unit/engine_backend/grammar.rs"]
mod tests;
