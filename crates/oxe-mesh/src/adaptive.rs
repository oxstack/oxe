//! All timing inputs are milliseconds except bandwidth (decimal megabits/s).
use crate::stage::CTX;
use std::collections::BTreeMap;
#[derive(Clone, Debug)]
pub struct Planner {
    pub rtt: f64,
    pub stages: [f64; 3],
    pub alpha: f64,
    pub draft: f64,
    pub mbps: f64,
    pub bytes_per_row: usize,
}
fn ewma(x: &mut f64, y: f64) {
    *x += 0.25 * (y - *x)
}
impl Planner {
    pub fn observe(
        &mut self,
        rtt: f64,
        compute: [f64; 3],
        accepted: usize,
        tried: usize,
        draft_ms: f64,
    ) {
        ewma(&mut self.rtt, rtt);
        for (x, y) in self.stages.iter_mut().zip(compute) {
            ewma(x, y)
        }
        if tried > 0 {
            ewma(&mut self.alpha, accepted as f64 / tried as f64);
            ewma(&mut self.draft, draft_ms / tried as f64)
        }
    }
    pub fn width(&self) -> usize {
        let mut best = (0., 1);
        let mut p = 1.;
        let mut emitted = 1.;
        for k in 1..=32 {
            p *= self.alpha;
            emitted += p;
            let ms = self.rtt
                + self.draft * k as f64
                + (k + 1) as f64
                    * (self.stages.iter().sum::<f64>()
                        + self.bytes_per_row as f64 * 0.008 / self.mbps);
            let rate = emitted / ms;
            if rate > best.0 {
                best = (rate, k)
            }
        }
        best.1
    }
}

#[derive(Default, Clone)]
struct State<T> {
    len: usize,
    link: Option<usize>,
    end: usize,
    next: BTreeMap<T, usize>,
}
/// Suffix automaton with an earlier occurrence for each state.
pub struct Sam<T = u8> {
    states: Vec<State<T>>,
    text: Vec<T>,
    last: usize,
}
impl<T: Default> Default for Sam<T> {
    fn default() -> Self {
        Self {
            states: vec![State::default()],
            text: vec![],
            last: 0,
        }
    }
}
impl<T: Copy + Default + Ord> Sam<T> {
    pub fn push(&mut self, c: T) {
        if self.text.len() == CTX {
            return;
        }
        let cur = self.states.len();
        self.states.push(State {
            len: self.text.len() + 1,
            end: self.text.len(),
            link: Some(0),
            ..State::default()
        });
        self.text.push(c);
        let mut at = Some(self.last);
        self.last = cur;
        while let Some(i) = at {
            if let Some(&q) = self.states[i].next.get(&c) {
                if self.states[i].len + 1 == self.states[q].len {
                    self.states[cur].link = Some(q)
                } else {
                    let clone = self.states.len();
                    let mut s = self.states[q].clone();
                    s.len = self.states[i].len + 1;
                    self.states.push(s);
                    self.states[q].link = Some(clone);
                    self.states[cur].link = Some(clone);
                    while let Some(j) = at {
                        if self.states[j].next.get(&c) != Some(&q) {
                            break;
                        }
                        self.states[j].next.insert(c, clone);
                        at = self.states[j].link
                    }
                }
                break;
            }
            self.states[i].next.insert(c, cur);
            at = self.states[i].link
        }
    }
    /// Fall back to the local bigram proxy when no longer suffix matches.
    pub fn draft(&self, k: usize) -> Vec<T> {
        let mut pos = self.states[self.last].link.unwrap_or(0);
        let mut out = vec![];
        while out.len() < k.min(32) {
            if pos == 0 {
                let last = out.last().or(self.text.last()).copied().unwrap_or_default();
                pos = self.states[0].next.get(&last).copied().unwrap_or_default();
            }
            let start = self.states[pos].end + 1;
            if pos == 0 || start >= self.text.len() {
                out.push(T::default());
                pos = 0;
                continue;
            }
            let c = self.text[start];
            out.push(c);
            pos = self.states[pos].next.get(&c).copied().unwrap_or(0)
        }
        out
    }
}
/// Speculative CPU work is disposable. Never expose a result from a rejected parent.
#[derive(Default)]
pub struct Wavefront(Option<(u64, usize, tokio::task::JoinHandle<Vec<u8>>)>);
impl Wavefront {
    pub fn start(
        &mut self,
        epoch: u64,
        pos: usize,
        job: impl FnOnce() -> Vec<u8> + Send + 'static,
    ) {
        self.rollback();
        self.0 = Some((epoch, pos, tokio::task::spawn_blocking(job)))
    }
    pub fn rollback(&mut self) {
        if let Some((_, _, job)) = self.0.take() {
            job.abort()
        }
    }
    pub async fn take(&mut self, epoch: u64, pos: usize) -> Option<Vec<u8>> {
        let (e, p, job) = self.0.take()?;
        if (e, p) != (epoch, pos) {
            job.abort();
            return None;
        }
        job.await.ok()
    }
}
