//! Greedy-only proposal state, owned by one generation including across yields.
use oxe_core::spec_policy::{propose_series, replaces_launch, DraftPolicy, Shortlist, SuffixIndex};
use tokenizer::Tokenizer;

#[derive(Default)]
pub struct Round {
    policy: DraftPolicy,
    ids: Vec<u32>,
    chances: Vec<f64>,
}

impl Round {
    pub fn offer(&mut self, id: u32, p: f64, n: usize) -> bool {
        self.chances.push(p);
        if !self.policy.may_verify(&self.chances, self.ids.len(), n) {
            self.chances.pop();
            return false;
        }
        self.ids.push(id);
        true
    }
}

pub(crate) struct Series {
    prompt_len: usize,
    index: SuffixIndex,
    vocab: Option<Shortlist>,
    pub round: Option<Box<Round>>,
    skip_copy: bool,
}
impl Series {
    pub fn new(prompt: &[u32]) -> Self {
        Self {
            prompt_len: prompt.len(),
            index: SuffixIndex::new(prompt),
            vocab: None,
            round: Some(Box::default()),
            skip_copy: false,
        }
    }
    pub fn propose(
        &mut self,
        tok: &Tokenizer,
        cache: &[u32],
        output: &[u32],
        window: usize,
    ) -> Option<Vec<u32>> {
        let anchor = *output.last()?;
        if window == 0 {
            return None;
        }
        if std::mem::take(&mut self.skip_copy) {
            return None;
        }
        let vocab = self.vocab.get_or_insert_with(|| {
            Shortlist(std::array::from_fn(|i| tok.token_id(&i.to_string())))
        });
        let series = propose_series(output, vocab, window);
        let mut block = vec![anchor];
        if series.len() == window {
            block.extend(series);
        } else {
            let (len, copy) = self
                .index
                .lookup(cache.get(..self.prompt_len)?, output, window);
            if !replaces_launch(len, copy.len(), window, true, false) {
                return None;
            }
            block.extend_from_slice(copy);
        }
        Some(block)
    }
    pub fn neural(&mut self) -> bool {
        self.round.as_mut().unwrap().policy.draft_next()
    }
    pub fn observe(
        &mut self,
        attempts: usize,
        extra: impl ExactSizeIterator<Item = u32>,
        elapsed: std::time::Duration,
        copy: bool,
    ) {
        let r = self.round.as_mut().unwrap();
        if copy {
            self.skip_copy = extra.len() == 0;
        } else {
            let accepted = extra.len();
            let hits = extra.zip(&r.ids).take_while(|(a, b)| a == *b).count();
            r.policy.calibrate(&r.chances, hits);
            r.policy.observe(
                attempts.max(accepted),
                accepted,
                elapsed.as_secs_f64() * 1000.,
                &[],
            );
        }
        r.ids.clear();
        r.chances.clear();
    }
}
