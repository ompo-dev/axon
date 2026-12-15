//! One authoritative observation store; scoped inference and retrieval are
//! derived views. Corrections never leave an old answer in either view.
use crate::{
    cognitive_conversation_memory::{DialogueMemory, EvidenceIndex, Turn},
    cognitive_event_grammar::{Grammar, ProjectionProgram, RelationalProgram, RelationalSession},
    cognitive_graph_memory::{GraphMemory, Matches},
    cognitive_hierarchy::Failure,
    cognitive_pathways::{PathMode, PathStats, Pathways},
    cognitive_realization::Realizer,
    cognitive_relational_tissue::Tissue,
    cognitive_semantic_frames::FrameBank,
    cognitive_semantic_graph::GraphBank,
    cognitive_span_reader::{Proposal, Reader},
};
use serde::Serialize;
use std::collections::VecDeque;

const MAX_RETRIEVAL_VIEWS: usize = 4;

struct RetrievalView<'a> {
    scope: u32,
    author: String,
    index: EvidenceIndex<'a>,
    paths: Pathways,
}

#[derive(Clone, Serialize)]
pub struct ClarificationChoice {
    pub value: Option<String>,
    pub observations: Vec<String>,
}

impl ClarificationChoice {
    fn observed(observation: &str, value: Option<String>) -> Self {
        Self {
            value,
            observations: vec![observation.to_owned()],
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Response {
    GraphReported {
        scope: u32,
        value: String,
        reports: Vec<(Turn, usize)>,
    },
    Reported {
        scope: u32,
        reports: Vec<(String, Turn)>,
    },
    Derived {
        value: String,
        scope: u32,
        observations: Vec<String>,
    },
    Evidence {
        scope: u32,
        turns: Vec<Turn>,
    },
    SpanCandidate {
        scope: u32,
        observation: Turn,
        span: Proposal,
    },
    Clarification {
        scope: u32,
        reason: &'static str,
        choices: Vec<ClarificationChoice>,
    },
    Unknown {
        scope: u32,
        reason: &'static str,
    },
}

impl Response {
    fn clarification_choice(&self) -> Option<ClarificationChoice> {
        let (value, observations) = match self {
            Self::GraphReported { value, reports, .. } => {
                (value, reports.iter().map(|(t, _)| t.id.clone()).collect())
            }
            Self::Reported { reports, .. } => (
                &reports.first()?.0,
                reports.iter().map(|(_, t)| t.id.clone()).collect(),
            ),
            Self::Derived {
                value,
                observations,
                ..
            } => (value, observations.clone()),
            _ => return None,
        };
        Some(ClarificationChoice {
            value: Some(value.clone()),
            observations,
        })
    }
}

pub struct IntegratedSession<'a> {
    memory: DialogueMemory,
    tissue: &'a Tissue,
    grammar: &'a Grammar,
    program: &'a RelationalProgram,
    projection: Option<&'a ProjectionProgram>,
    reasoning_scope: u32,
    reasoning: RelationalSession<'a>,
    sound: bool,
    cache: VecDeque<RetrievalView<'a>>,
    cache_capacity: usize,
    builds: u64,
    replays: u64,
    path_mode: PathMode,
    frames: Option<&'a FrameBank>,
    contextual: bool,
    graphs: Option<(&'a GraphBank, GraphMemory)>,
    realizer: Option<&'a Realizer>,
    reader: Option<(&'a Reader, i32)>,
    arbitration: bool,
}
impl<'a> IntegratedSession<'a> {
    pub fn new(
        memory: DialogueMemory,
        tissue: &'a Tissue,
        grammar: &'a Grammar,
        program: &'a RelationalProgram,
        projection: Option<&'a ProjectionProgram>,
        reasoning_scope: u32,
    ) -> Result<Self, Failure> {
        if reasoning_scope == 0 {
            return Err(Failure::Invalid);
        }
        let mut s = Self {
            memory,
            tissue,
            grammar,
            program,
            projection,
            reasoning_scope,
            reasoning: program.session(grammar),
            sound: true,
            cache: VecDeque::new(),
            cache_capacity: 1,
            builds: 0,
            replays: 0,
            path_mode: PathMode::Off,
            frames: None,
            contextual: false,
            graphs: None,
            realizer: None,
            reader: None,
            arbitration: false,
        };
        s.rebuild_reasoning();
        Ok(s)
    }
    fn rebuild_reasoning(&mut self) {
        let mut r = self.program.session(self.grammar);
        if let Some(p) = self.projection {
            r = r.with_projections(p);
        }
        self.sound = true;
        for t in self
            .memory
            .turns()
            .iter()
            .filter(|t| t.session == self.reasoning_scope)
        {
            if !matches!(r.observe(&t.text), Ok(true)) {
                self.sound = false;
                break;
            }
        }
        self.reasoning = r;
        self.replays = self.replays.saturating_add(1);
    }
    fn invalidate(&mut self, scope: u32) {
        self.cache
            .retain(|view| view.scope != scope && view.scope != 0);
    }
    pub fn observe(&mut self, turn: Turn) -> Result<(), Failure> {
        let scope = turn.session;
        self.memory.observe(turn)?;
        if let Some((bank, index)) = &mut self.graphs {
            index.upsert(bank, self.memory.turns().last().unwrap());
        }
        self.invalidate(scope);
        if scope == self.reasoning_scope && self.sound {
            // Append is incremental. Any unrecognized or exhausted event
            // disables derivation until a revision/retraction rebuilds it.
            self.sound = matches!(
                self.reasoning
                    .observe(&self.memory.turns().last().unwrap().text),
                Ok(true)
            );
        }
        Ok(())
    }
    pub fn revise(&mut self, id: &str, text: String) -> Result<(), Failure> {
        let scope = self.memory.turn(id).ok_or(Failure::Invalid)?.session;
        self.memory.revise(id, text)?;
        if let Some((bank, index)) = &mut self.graphs {
            index.upsert(bank, self.memory.turn(id).unwrap());
        }
        self.invalidate(scope);
        if scope == self.reasoning_scope {
            self.rebuild_reasoning();
        }
        Ok(())
    }
    pub fn retract(&mut self, id: &str) -> bool {
        let Some(scope) = self.memory.turn(id).map(|t| t.session) else {
            return false;
        };
        if !self.memory.retract(id) {
            return false;
        }
        if let Some((_, index)) = &mut self.graphs {
            index.remove(id);
        }
        self.invalidate(scope);
        if scope == self.reasoning_scope {
            self.rebuild_reasoning();
        }
        true
    }
    pub fn snapshot(&self) -> Result<Vec<u8>, Failure> {
        self.memory.snapshot()
    }
    pub fn with_paths(mut self, mode: PathMode) -> Self {
        self.path_mode = mode;
        for view in &mut self.cache {
            view.paths = Pathways::new(mode);
        }
        self
    }
    pub fn path_stats(&self) -> PathStats {
        self.cache
            .back()
            .map_or_else(PathStats::default, |v| v.paths.stats())
    }
    pub fn with_frames(mut self, frames: &'a FrameBank) -> Self {
        self.frames = Some(frames);
        self
    }
    pub fn with_graphs(mut self, bank: &'a GraphBank) -> Self {
        self.graphs = Some((bank, GraphMemory::from_turns(bank, self.memory.turns())));
        self
    }
    pub fn graph_stats(&self) -> Option<(usize, usize, u64, u64)> {
        self.graphs.as_ref().map(|(_, index)| index.stats())
    }
    pub fn with_realizer(mut self, realizer: &'a Realizer) -> Self {
        self.realizer = Some(realizer);
        self
    }
    /// Reformulate a specific retained observation. The caller receives
    /// no synthetic facts when the parser or verifier cannot support it.
    pub fn reformulate_report(
        &self,
        id: &str,
        scope: u32,
        speaker: &str,
    ) -> Result<Option<String>, Failure> {
        let Some(realizer) = self.realizer else {
            return Ok(None);
        };
        let Some((parser, _)) = &self.graphs else {
            return Ok(None);
        };
        let Some(t) = self.memory.turn(id).filter(|t| {
            (scope == 0 || t.session == scope) && (speaker.is_empty() || t.speaker == speaker)
        }) else {
            return Ok(None);
        };
        let text = crate::cognitive_graph_memory::terminal(&t.text, '.');
        if text.split_whitespace().last() != Some(".") {
            return Ok(None);
        }
        realizer.paraphrase(&text, parser)
    }
    pub fn with_contextual_memory(mut self) -> Self {
        self.contextual = true;
        self.cache.clear();
        self
    }
    pub fn with_scoped_retrieval_cache(mut self) -> Self {
        self.cache_capacity = MAX_RETRIEVAL_VIEWS;
        self
    }
    pub fn with_evidence_arbitration(mut self) -> Self {
        self.arbitration = true;
        self
    }
    pub fn with_reader(mut self, reader: &'a Reader, min_margin: i32) -> Self {
        self.reader = Some((reader, min_margin));
        self.arbitration = true;
        self
    }
    pub fn stats(&self) -> (usize, u64, u64) {
        (self.memory.turns().len(), self.builds, self.replays)
    }
    /// Resolve a query at an explicit observed event, without looking at
    /// later turns or modifying the live session. Corrections/retractions
    /// apply to the reconstructed history, not to a revision-time ledger.
    pub fn ask_at(
        &self,
        cutoff: &str,
        scope: u32,
        speaker: &str,
        question: &str,
        k: usize,
    ) -> Result<Response, Failure> {
        if cutoff.len() > 128 || question.len() > 8192 || speaker.len() > 256 || k > 64 {
            return Err(Failure::Budget);
        }
        let Some(memory) = self.memory.through(cutoff) else {
            return Ok(Response::Unknown {
                scope,
                reason: "unknown_cutoff",
            });
        };
        let mut past = Self::new(
            memory,
            self.tissue,
            self.grammar,
            self.program,
            self.projection,
            self.reasoning_scope,
        )?;
        past.frames = self.frames;
        past.contextual = self.contextual;
        past.arbitration = self.arbitration;
        past.reader = self.reader;
        if let Some((bank, _)) = &self.graphs {
            past = past.with_graphs(bank);
        }
        past.ask(scope, speaker, question, k)
    }
    pub fn ask(
        &mut self,
        scope: u32,
        speaker: &str,
        question: &str,
        k: usize,
    ) -> Result<Response, Failure> {
        self.ask_with_history(scope, speaker, question, "", k)
    }

    /// Prior questions guide the span reader and never enter the observation store.
    pub fn ask_with_history(
        &mut self,
        scope: u32,
        speaker: &str,
        question: &str,
        history: &str,
        k: usize,
    ) -> Result<Response, Failure> {
        if question.len() > 8192 || history.len() > 8192 || speaker.len() > 256 || k > 64 {
            return Err(Failure::Budget);
        }
        if self.arbitration {
            if k == 0 {
                return Ok(Response::Unknown {
                    scope,
                    reason: "no_evidence",
                });
            }
            if let Some(v) = self.arbitrate(scope, speaker, question, k)? {
                return Ok(v);
            }
        } else {
            if let Some(v) = self.derive(scope, question)? {
                return Ok(v);
            }
            if let Some(v) = self.report(scope, speaker, question, k)? {
                return Ok(v);
            }
            if let Some(v) = self.graph_report(scope, speaker, question, k)? {
                return Ok(v);
            }
        }
        let evidence = self.evidence(scope, speaker, question, k)?;
        if let (Some((reader, min_margin)), Response::Evidence { turns, .. }) =
            (self.reader, &evidence)
        {
            let mut best: Option<(&Turn, Proposal)> = None;
            for turn in turns.iter().take(8) {
                let Ok(Some(span)) = reader.propose(question, history, &turn.text) else {
                    continue;
                };
                if span.margin <= min_margin {
                    continue;
                }
                if let Some((first, candidate)) = &best
                    && candidate.text != span.text
                {
                    return Ok(Response::Clarification {
                        scope,
                        reason: "competing_spans",
                        choices: vec![
                            ClarificationChoice::observed(&first.id, Some(candidate.text.clone())),
                            ClarificationChoice::observed(&turn.id, Some(span.text)),
                        ],
                    });
                }
                if best
                    .as_ref()
                    .is_none_or(|(_, old)| span.margin > old.margin)
                {
                    best = Some((turn, span));
                }
            }
            if let Some((turn, span)) = best {
                return Ok(Response::SpanCandidate {
                    scope,
                    observation: turn.clone(),
                    span,
                });
            }
        }
        Ok(evidence)
    }

    fn arbitrate(
        &mut self,
        scope: u32,
        speaker: &str,
        question: &str,
        k: usize,
    ) -> Result<Option<Response>, Failure> {
        let graph = self.graph_report(scope, speaker, question, k)?;
        let frame = self.report(scope, speaker, question, k)?;
        let derived = if speaker.is_empty()
            || self
                .memory
                .turns()
                .iter()
                .filter(|t| t.session == scope)
                .all(|t| t.speaker == speaker)
        {
            self.derive(scope, question)?
        } else {
            None
        };
        let candidates = [graph, frame, derived];
        let mut value = None;
        let mut selected = None;
        for (i, response) in candidates
            .iter()
            .enumerate()
            .filter_map(|(i, r)| Some((i, r.as_ref()?)))
        {
            let next = match response {
                Response::GraphReported { value, .. } | Response::Derived { value, .. } => value,
                Response::Reported { reports, .. } => &reports[0].0,
                Response::Clarification { choices, .. } => {
                    return Ok(Some(Response::Clarification {
                        scope,
                        reason: "conflicting_evidence",
                        choices: choices.clone(),
                    }));
                }
                Response::Unknown {
                    reason: "ambiguous_projection",
                    ..
                } => {
                    return Ok(Some(Response::Clarification {
                        scope,
                        reason: "conflicting_evidence",
                        choices: Vec::new(),
                    }));
                }
                _ => continue,
            };
            if value.is_some_and(|v: &String| v != next) {
                let choices = selected
                    .and_then(|previous: usize| candidates[previous].as_ref())
                    .into_iter()
                    .chain(std::iter::once(response))
                    .filter_map(Response::clarification_choice)
                    .collect();
                return Ok(Some(Response::Clarification {
                    scope,
                    reason: "competing_interpretations",
                    choices,
                }));
            }
            value = Some(next);
            selected.get_or_insert(i);
        }
        if let Some(i) = selected {
            return Ok(candidates.into_iter().nth(i).flatten());
        }
        // A recognized derivation with inadequate observations still owns
        // the question when no independent structured route has answered it.
        Ok(candidates.into_iter().nth(2).flatten())
    }

    fn derive(&self, scope: u32, question: &str) -> Result<Option<Response>, Failure> {
        if scope == self.reasoning_scope && self.reasoning.supports_question(question) {
            if !self.sound {
                return Ok(Some(Response::Unknown {
                    scope,
                    reason: "uninterpreted_observation",
                }));
            }
            if let Some((_, true)) = self.reasoning.projection(question)? {
                return Ok(Some(Response::Unknown {
                    scope,
                    reason: "ambiguous_projection",
                }));
            }
            if let Some(value) = self.reasoning.ask(question)? {
                return Ok(Some(Response::Derived {
                    value,
                    scope,
                    observations: self
                        .memory
                        .turns()
                        .iter()
                        .filter(|t| t.session == scope)
                        .map(|t| t.id.clone())
                        .collect(),
                }));
            }
            return Ok(Some(Response::Unknown {
                scope,
                reason: "insufficient_state",
            }));
        }
        Ok(None)
    }

    fn report(
        &self,
        scope: u32,
        speaker: &str,
        question: &str,
        k: usize,
    ) -> Result<Option<Response>, Failure> {
        let Some(frames) = self.frames else {
            return Ok(None);
        };
        let Some(query) = frames.report_query(question)? else {
            return Ok(None);
        };
        let mut reports: Vec<(String, Turn)> = Vec::new();
        for turn in self.memory.turns().iter().filter(|t| {
            (scope == 0 || t.session == scope)
                && (!self.arbitration || speaker.is_empty() || t.speaker == speaker)
        }) {
            if !self.arbitration && reports.len() == k {
                break;
            }
            if let Some(value) = query.extract(&turn.text) {
                if self.arbitration
                    && let Some((first_value, first_turn)) = reports.first()
                    && *first_value != value
                {
                    return Ok(Some(Response::Clarification {
                        scope,
                        reason: "conflicting_reports",
                        choices: vec![
                            ClarificationChoice::observed(
                                &first_turn.id,
                                Some(first_value.clone()),
                            ),
                            ClarificationChoice::observed(&turn.id, Some(value)),
                        ],
                    }));
                }
                if reports.len() < k {
                    reports.push((value, turn.clone()));
                }
            }
        }
        Ok(Some(if reports.is_empty() {
            Response::Unknown {
                scope,
                reason: "no_direct_report",
            }
        } else {
            Response::Reported { scope, reports }
        }))
    }

    fn graph_report(
        &mut self,
        scope: u32,
        speaker: &str,
        question: &str,
        k: usize,
    ) -> Result<Option<Response>, Failure> {
        if let Some((bank, index)) = &mut self.graphs {
            match index.ask(bank, scope, speaker, question, k)? {
                Matches::Unsupported => {}
                Matches::Absent => {
                    return Ok(Some(Response::Unknown {
                        scope,
                        reason: "no_graph_report",
                    }));
                }
                Matches::Conflict(options) => {
                    return Ok(Some(if self.arbitration {
                        Response::Clarification {
                            scope,
                            reason: "conflicting_graph_reports",
                            choices: options
                                .into_iter()
                                .map(|(id, value)| ClarificationChoice::observed(&id, value))
                                .collect(),
                        }
                    } else {
                        Response::Unknown {
                            scope,
                            reason: "conflicting_graph_reports",
                        }
                    }));
                }
                Matches::Reports(bindings) => {
                    let value = bindings[0].1.lemma.clone();
                    let reports = bindings
                        .into_iter()
                        .map(|(id, b)| {
                            self.memory
                                .turn(&id)
                                .map(|t| (t.clone(), b.source_position))
                                .ok_or(Failure::Invalid)
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    return Ok(Some(Response::GraphReported {
                        scope,
                        value,
                        reports,
                    }));
                }
            }
        }
        Ok(None)
    }

    fn evidence(
        &mut self,
        scope: u32,
        speaker: &str,
        question: &str,
        k: usize,
    ) -> Result<Response, Failure> {
        // Only the requested scope is indexed, including its own IDF.
        // A retrieved message is evidence, never a synthesized answer.
        let author = if self.arbitration { speaker } else { "" };
        let selected = self
            .cache
            .iter()
            .position(|v| v.scope == scope && v.author == author);
        if let Some(position) = selected {
            let view = self.cache.remove(position).expect("found retrieval view");
            self.cache.push_back(view);
        } else {
            let view = if !author.is_empty() {
                self.memory.scoped_to(scope, author)
            } else if scope != 0 {
                self.memory.scoped(scope)
            } else {
                self.memory.clone()
            };
            if self.cache.len() == self.cache_capacity {
                self.cache.pop_front();
            }
            self.cache.push_back(RetrievalView {
                scope,
                author: author.to_owned(),
                index: EvidenceIndex::owned(view, self.tissue, self.contextual),
                paths: Pathways::new(self.path_mode),
            });
            self.builds = self.builds.saturating_add(1);
        }
        let view = self.cache.back_mut().expect("selected retrieval view");
        let index = &view.index;
        let ids = view
            .paths
            .resolve(speaker, question, k, || index.rank(speaker, question, k))?;
        let turns = ids
            .into_iter()
            .map(|i| index.turn_at(i).clone())
            .collect::<Vec<_>>();
        if turns.is_empty() {
            Ok(Response::Unknown {
                scope,
                reason: "no_evidence",
            })
        } else {
            Ok(Response::Evidence { scope, turns })
        }
    }
}
