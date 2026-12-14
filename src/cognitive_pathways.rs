//! Bounded, disposable access paths to immutable evidence. Frequent use
//! strengthens an access path, not the truth of the retrieved observation.
//! The clock counts requests, not biological time. Losing a path never
//! removes its canonical memory.
use std::collections::BTreeMap;

const CAPACITY: usize = 128;
const PROBATION: usize = 256;
const MAX_KEY_BYTES: usize = 512;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PathMode {
    #[default]
    Off,
    Lru,
    Adaptive,
    Window,
}
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    speaker: String,
    query: String,
    k: usize,
}
impl Key {
    fn new(speaker: &str, query: &str, k: usize) -> Option<Self> {
        (speaker.len().saturating_add(query.len()) <= MAX_KEY_BYTES).then(|| Self {
            speaker: speaker.into(),
            query: query.into(),
            k,
        })
    }
}
#[derive(Default)]
struct Trace {
    recent: u32,
    stable: u32,
    last: u64,
}
impl Trace {
    fn decayed(&self, now: u64) -> (u32, u32) {
        let age = now.saturating_sub(self.last);
        let f = |x: u32, t: u64| ((u64::from(x) * t) / (t.saturating_add(age))) as u32;
        (f(self.recent, 64), f(self.stable, 2048))
    }
    fn reinforce(&mut self, now: u64) {
        let (r, s) = self.decayed(now);
        self.recent = (r + 64).min(1024);
        self.stable = (s + 8).min(512);
        self.last = now;
    }
    fn priority(&self, now: u64) -> u32 {
        let (r, s) = self.decayed(now);
        r + 2 * s
    }
}
struct Path {
    trace: Trace,
    indices: Vec<usize>,
    consolidated: bool,
}
#[derive(Default, Clone, Copy, serde::Serialize)]
pub struct PathStats {
    pub requests: u64,
    pub hits: u64,
    pub searches: u64,
    pub admissions: u64,
    pub evictions: u64,
    pub paths: usize,
    pub probation: usize,
    pub consolidated: usize,
    pub logical_bytes: usize,
}
#[derive(Default)]
pub(crate) struct Pathways {
    mode: PathMode,
    clock: u64,
    paths: BTreeMap<Key, Path>,
    probation: BTreeMap<Key, Trace>,
    stats: PathStats,
}
impl Pathways {
    pub fn new(mode: PathMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }
    fn promote(&mut self, key: &Key, now: u64) {
        const PROTECTED: usize = 96;
        let p = &self.paths[key];
        if p.consolidated {
            return;
        }
        let strength = p.trace.priority(now);
        if self.paths.values().filter(|p| p.consolidated).count() >= PROTECTED {
            let (victim, priority) = self
                .paths
                .iter()
                .filter(|(_, p)| p.consolidated)
                .min_by_key(|(_, p)| (p.trace.priority(now), p.trace.last))
                .map(|(k, p)| (k.clone(), p.trace.priority(now)))
                .unwrap();
            if strength < priority {
                return;
            }
            self.paths.get_mut(&victim).unwrap().consolidated = false;
        }
        self.paths.get_mut(key).unwrap().consolidated = true;
    }
    pub fn resolve<E>(
        &mut self,
        speaker: &str,
        query: &str,
        k: usize,
        search: impl FnOnce() -> Result<Vec<usize>, E>,
    ) -> Result<Vec<usize>, E> {
        self.clock = self.clock.saturating_add(1);
        let now = self.clock;
        self.stats.requests = self.stats.requests.saturating_add(1);
        let key = if self.mode == PathMode::Off {
            None
        } else {
            Key::new(speaker, query, k)
        };
        if let Some(key) = &key
            && let Some(path) = self.paths.get_mut(key)
        {
            let promote = self.mode == PathMode::Window
                && !path.consolidated
                && path.trace.decayed(now).0 >= 16;
            path.trace.reinforce(now);
            let indices = path.indices.clone();
            self.stats.hits = self.stats.hits.saturating_add(1);
            if promote {
                self.promote(key, now);
            }
            return Ok(indices);
        }
        self.stats.searches = self.stats.searches.saturating_add(1);
        let indices = search()?;
        let Some(key) = key else {
            return Ok(indices);
        };
        // Do not create persistent paths for abstentions.
        if indices.is_empty() {
            return Ok(indices);
        }
        let mut trace = Trace::default();
        if self.mode == PathMode::Adaptive {
            if let Some(mut t) = self.probation.remove(&key) {
                // Require a second sufficiently recent visit before allocating
                // a consolidated path. Old isolated visits decay away.
                if t.decayed(now).0 >= 16 {
                    trace = t;
                } else {
                    t = Trace::default();
                    t.reinforce(now);
                    self.probation.insert(key, t);
                    return Ok(indices);
                }
            } else {
                if self.probation.len() == PROBATION
                    && let Some(v) = self
                        .probation
                        .iter()
                        .min_by_key(|(_, t)| (t.priority(now), t.last))
                        .map(|(k, _)| k.clone())
                {
                    self.probation.remove(&v);
                }
                trace.reinforce(now);
                self.probation.insert(key, trace);
                return Ok(indices);
            }
        }
        trace.reinforce(now);
        if self.paths.len() == CAPACITY {
            let victim = self
                .paths
                .iter()
                .filter(|(_, p)| self.mode != PathMode::Window || !p.consolidated)
                .min_by_key(|(_, p)| {
                    if matches!(self.mode, PathMode::Lru | PathMode::Window) {
                        (0, p.trace.last)
                    } else {
                        (p.trace.priority(now), p.trace.last)
                    }
                })
                .map(|(k, p)| (k.clone(), p.trace.priority(now)))
                .unwrap();
            if self.mode == PathMode::Adaptive && trace.priority(now) < victim.1 {
                // Preserve the expensive established route; retain bounded
                // short-term evidence so repeated attempts can earn admission.
                if self.probation.len() < PROBATION {
                    self.probation.insert(key, trace);
                }
                return Ok(indices);
            }
            self.paths.remove(&victim.0);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        self.paths.insert(
            key,
            Path {
                trace,
                indices: indices.clone(),
                consolidated: self.mode == PathMode::Adaptive,
            },
        );
        self.stats.admissions = self.stats.admissions.saturating_add(1);
        Ok(indices)
    }
    pub fn stats(&self) -> PathStats {
        let mut s = self.stats;
        s.paths = self.paths.len();
        s.probation = self.probation.len();
        s.consolidated = self.paths.values().filter(|p| p.consolidated).count();
        s.logical_bytes = self
            .paths
            .iter()
            .map(|(k, p)| {
                k.speaker.len()
                    + k.query.len()
                    + std::mem::size_of::<usize>()
                    + std::mem::size_of::<Trace>()
                    + std::mem::size_of::<bool>()
                    + p.indices.len() * std::mem::size_of::<usize>()
            })
            .sum::<usize>()
            + self
                .probation
                .keys()
                .map(|k| {
                    k.speaker.len()
                        + k.query.len()
                        + std::mem::size_of::<usize>()
                        + std::mem::size_of::<Trace>()
                })
                .sum::<usize>();
        s
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strengthening_decay_and_scan_resistance() {
        let mut p = Pathways::new(PathMode::Adaptive);
        for _ in 0..3 {
            assert_eq!(
                p.resolve("", "rare", 1, || Ok::<_, ()>(vec![3])).unwrap(),
                [3]
            );
        }
        for i in 0..512 {
            p.resolve("", &format!("scan{i}"), 1, || Ok::<_, ()>(vec![i]))
                .unwrap();
        }
        assert_eq!(
            p.resolve("", "rare", 1, || panic!("consolidated path lost"))
                .unwrap_or_else(|_: ()| unreachable!()),
            [3]
        );
        let stats = p.stats();
        assert_eq!(stats.hits, 2);
        assert!(stats.probation <= PROBATION && stats.paths <= CAPACITY);
        let mut t = Trace::default();
        t.reinforce(1);
        let (r, s) = t.decayed(2049);
        assert!(r < 4 && s >= 4);
    }
    #[test]
    fn distinct_query_shapes_and_empty_results() {
        let mut p = Pathways::new(PathMode::Lru);
        p.resolve("a", "q", 1, || Ok::<_, ()>(vec![1])).unwrap();
        assert_eq!(
            p.resolve("b", "q", 1, || Ok::<_, ()>(vec![2])).unwrap(),
            [2]
        );
        assert_eq!(
            p.resolve("a", "q", 2, || Ok::<_, ()>(vec![1, 2])).unwrap(),
            [1, 2]
        );
        p.resolve("a", "empty", 1, || Ok::<_, ()>(vec![])).unwrap();
        assert_eq!(p.stats().paths, 3);
    }
    #[test]
    fn window_retains_repeated_routes_without_delaying_reuse() {
        let mut p = Pathways::new(PathMode::Window);
        p.resolve("", "rare", 1, || Ok::<_, ()>(vec![3])).unwrap();
        p.resolve("", "rare", 1, || panic!("window must reuse"))
            .unwrap_or_else(|_: ()| unreachable!());
        for i in 0..512 {
            p.resolve("", &format!("scan{i}"), 1, || Ok::<_, ()>(vec![i]))
                .unwrap();
        }
        assert_eq!(
            p.resolve("", "rare", 1, || panic!("protected route lost"))
                .unwrap_or_else(|_: ()| unreachable!()),
            [3]
        );
        assert_eq!(p.stats().hits, 2);
        assert_eq!(p.stats().consolidated, 1);
        assert!(p.stats().paths <= CAPACITY);
        for i in 0..160 {
            for _ in 0..3 {
                p.resolve("", &format!("new{i}"), 1, || Ok::<_, ()>(vec![i]))
                    .unwrap();
            }
        }
        assert!(p.stats().consolidated <= 96 && p.stats().paths <= 128);
    }
}
