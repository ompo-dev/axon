use axon_uic::{
    cognitive_conversation_memory::{DialogueMemory, Turn},
    cognitive_event_grammar::{Grammar, ProjectionProgram, RelationalProgram},
    cognitive_integrated_session::{IntegratedSession, Response},
    cognitive_relational_tissue::Tissue,
    structural::algorithm::{
        matrix::{Domain, multiply},
        tensor_geometry::{RankField, matrix_geometry},
        wire_geometry::{Restriction, SharedIndex, local_restriction, shared_index_cost},
    },
};
use serde_json::json;
use std::{fs::File, io::Read, path::Path};

pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub(crate) struct Native {
    tissue: Tissue,
    grammar: Grammar,
    relation: RelationalProgram,
    projection: ProjectionProgram,
}

impl Native {
    pub(crate) fn open(root: &Path) -> Result<Self> {
        let read = |name, max| read_bounded(&root.join(name), max);
        Ok(Self {
            tissue: Tissue::restore(&read("tissue.axti", 4 * 1024 * 1024)?)
                .map_err(|e| format!("Tecido AXON inválido ({e:?})"))?,
            grammar: Grammar::restore(&read("grammar.json", 65_536)?)
                .map_err(|e| format!("Gramática AXON inválida ({e:?})"))?,
            relation: RelationalProgram::restore(&read("relations.json", 65_536)?)
                .map_err(|e| format!("Programa AXON inválido ({e:?})"))?,
            projection: ProjectionProgram::restore(&read("projection.json", 65_536)?)
                .map_err(|e| format!("Projeção AXON inválida ({e:?})"))?,
        })
    }

    pub(crate) fn session(&self) -> Result<IntegratedSession<'_>> {
        Ok(IntegratedSession::new(
            DialogueMemory::default(),
            &self.tissue,
            &self.grammar,
            &self.relation,
            Some(&self.projection),
            1,
        )
        .map_err(|e| format!("Sessão AXON indisponível ({e:?})"))?
        .with_contextual_memory()
        .with_evidence_arbitration())
    }
}

pub(crate) fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|e| format!("{} ({e})", path.display()))?
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(format!("Arquivo acima do limite: {}", path.display()).into());
    }
    Ok(bytes)
}

fn observation(text: &str, turn: u64) -> Turn {
    Turn {
        id: format!("mensagem-{turn}"),
        session: 1,
        speaker: "usuario".into(),
        text: text.into(),
        date: "sessão atual".into(),
    }
}

pub(crate) fn handle(
    session: &mut IntegratedSession<'_>,
    root: &Path,
    input: &str,
    history: &str,
    turn: u64,
) -> Result<String> {
    let lowered = input.to_lowercase();
    if let Some(index) = DEMOS.iter().position(|demo| demo.prompt == input) {
        let values = demo(root, index)?;
        return Ok(format!("{}\n\n{}", values.0, values.1));
    }
    if matches!(
        lowered.trim_end_matches(['!', '.', '?']),
        "oi" | "olá" | "ola" | "hello"
    ) {
        return Ok("Olá! Posso consultar o que você me ensinar nesta conversa e executar os exemplos nativos. Experimente «Lembre que meu projeto se chama Jatobá.»".into());
    }
    if let Some(prefix) = ["/lembrar ", "lembre que ", "registre que "]
        .into_iter()
        .find(|p| lowered.starts_with(p))
    {
        let note = input[prefix.len()..].trim();
        if note.is_empty() {
            return Ok("Escreva o que você quer registrar nesta conversa.".into());
        }
        session
            .observe(observation(note, turn))
            .map_err(|e| format!("Registro recusado ({e:?})"))?;
        return Ok(format!("Registrei nesta conversa.\n«{note}»"));
    }
    if matches!(lowered.as_str(), "/geometria" | "/matriz") {
        let values = demo(root, usize::from(lowered == "/matriz"))?;
        return Ok(format!("{}\n\n{}", values.0, values.1));
    }
    let response = session
        .ask_with_history(1, "usuario", input, history, 2)
        .map_err(|e| format!("Consulta AXON recusada ({e:?})"))?;
    Ok(match response {
        Response::Derived { value, observations, .. } => format!("{value}\nBase: {}", observations.join(", ")),
        Response::GraphReported { value, .. } | Response::SpanCandidate { span: axon_uic::cognitive_span_reader::Proposal { text: value, .. }, .. } =>
            format!("O contexto indica «{value}»."),
        Response::Reported { reports, .. } => reports.into_iter().map(|(value, turn)| format!("{value}\n«{}»", turn.text)).collect::<Vec<_>>().join("\n\n"),
        Response::Evidence { turns, .. } => {
            let excerpts = turns.iter().map(|turn| format!("«{}»", turn.text)).collect::<Vec<_>>().join("\n");
            format!("Encontrei no contexto:\n{excerpts}")
        }
        Response::Clarification { choices, .. } => {
            let options = choices.iter().filter_map(|choice| choice.value.as_deref()).collect::<Vec<_>>();
            if options.is_empty() {
                "Qual parte do contexto você quer que eu consulte?".into()
            } else {
                format!("Encontrei mais de uma possibilidade: {}. Qual delas você quer investigar?", options.join(" · "))
            }
        }
        Response::Unknown { .. } => "Ainda preciso de contexto para responder. Você pode informar um fato com «Lembre que …» ou abrir uma demonstração em F2.".into(),
    })
}

pub(crate) struct Demo {
    pub name: &'static str,
    pub description: &'static str,
    pub prompt: &'static str,
}

pub(crate) const DEMOS: [Demo; 4] = [
    Demo {
        name: "Geometria de tensores",
        description: "Custo de replicar um índice entre três pontos.",
        prompt: "Em um triângulo com lados 3, 4 e 5, três índices independentes de 256 valores passam um por aresta. Qual é o custo total antes e depois de colocar também no terceiro vértice o índice da aresta de comprimento 3? Use comprimento por bit em uma aresta e semiperímetro por bit para três pontos.",
    },
    Demo {
        name: "Produto exato de matrizes",
        description: "Multiplicação nativa de duas matrizes inteiras.",
        prompt: "Multiplique as matrizes [[1, 2], [3, 4]] e [[5, 6], [7, 8]], nessa ordem. Mostre a matriz resultante.",
    },
    Demo {
        name: "Contexto recuperável",
        description: "Partida limpa, registro explícito e consulta à evidência.",
        prompt: "Lembre este fato para responder agora: o projeto Jatobá será apresentado em Porto Alegre. Em qual cidade o projeto Jatobá será apresentado?",
    },
    Demo {
        name: "Posto de Koszul",
        description: "Cota inferior finita para o tensor de multiplicação 2×2.",
        prompt: "Considere o tensor da multiplicação 2×2. Projete a primeira perna pelas três formas dadas por I, diag(0, 1) e [[0, 1], [1, 0]]. Qual é o posto do primeiro achatamento de Koszul módulo 65521, e que cota inferior ele dá para o posto de fronteira?",
    },
];

fn packet(points: &[[i32; 2]]) -> Result<SharedIndex> {
    Ok(serde_json::from_value(
        json!({"sites":points,"cardinality":256}),
    )?)
}

pub(crate) fn demo(root: &Path, which: usize) -> Result<(String, String)> {
    Ok(match which {
        0 => {
            let (a, b, c) = ([0, 0], [3, 0], [0, 4]);
            let before = [packet(&[a, b])?, packet(&[b, c])?, packet(&[c, a])?];
            let after = [packet(&[a, b, c])?, packet(&[b, c])?, packet(&[c, a])?];
            let receipt = local_restriction(&before, &after).map_err(|e| e.to_string())?;
            let blocked = receipt.verdict == Restriction::Obstructed;
            (
                format!(
                    "Custo inicial {:.0}. Com a réplica, {:.0} bits·distância.",
                    receipt.source.total, receipt.target.total
                ),
                if blocked {
                    "A restrição local exata está obstruída. O limite inferior do alvo excede o limite superior da fonte.".into()
                } else {
                    "O verificador retornou inconclusivo.".into()
                },
            )
        }
        1 => {
            let result = multiply([2; 3], Domain::Integers, &[1, 2, 3, 4], &[5, 6, 7, 8])
                .map_err(|e| e.to_string())?;
            (
                format!(
                    "[[{}, {}], [{}, {}]]",
                    result[0], result[1], result[2], result[3]
                ),
                "Produto inteiro executado pelo motor de matrizes do AXON.".into(),
            )
        }
        2 => {
            let model = Native::open(root)?;
            let mut session = model.session()?;
            session
                .observe(observation(
                    "O projeto Jatobá será apresentado em Porto Alegre.",
                    1,
                ))
                .map_err(|e| format!("{e:?}"))?;
            (
                handle(
                    &mut session,
                    root,
                    "Em qual cidade o projeto Jatobá será apresentado?",
                    "",
                    2,
                )?,
                "Consulta executada em uma sessão de teste isolada.".into(),
            )
        }
        3 => {
            let projection = [vec![1, 0, 0, 1], vec![0, 0, 0, 1], vec![0, 1, 1, 0]];
            let r = matrix_geometry([2; 3], &projection, RankField::Prime65521, 500_000)
                .map_err(|e| e.to_string())?;
            (
                format!(
                    "Posto do achatamento {}. Posto de fronteira ≥ {}.",
                    r.koszul_rank, r.border_rank_at_least
                ),
                format!(
                    "Matriz {} × {} sobre F₆₅₅₂₁. Achatamentos ordinários {:?}.",
                    r.koszul_shape[0], r.koszul_shape[1], r.ordinary_flattening_ranks
                ),
            )
        }
        _ => return Err("Demonstração inválida.".into()),
    })
}

pub(crate) fn checks(root: &Path) -> Vec<(&'static str, Result<String>)> {
    let expected = [
        "96",
        "[[19, 22], [43, 50]]",
        "Porto Alegre",
        "Posto do achatamento 12",
    ];
    let mut out: Vec<_> = DEMOS
        .iter()
        .enumerate()
        .map(|(i, demo_entry)| {
            let outcome = demo(root, i).and_then(|(a, b)| {
                if a.contains(expected[i])
                    && (i != 0 || (a.contains("120") && b.contains("obstruída")))
                {
                    Ok(a)
                } else {
                    Err(format!("Valor inesperado: {a}").into())
                }
            });
            (demo_entry.name, outcome)
        })
        .collect();
    out.push((
        "Cotas diádicas",
        (|| {
            let index = serde_json::from_value::<SharedIndex>(
                json!({"sites":[[0,0],[1,1]],"cardinality":3}),
            )?;
            let cost = shared_index_cost(&[index]).map_err(|e| e.to_string())?;
            let scale = (1u64 << cost.bounds.fractional_bits) as f64;
            let interval = [
                cost.bounds.lower as f64 / scale,
                cost.bounds.upper as f64 / scale,
            ];
            let oracle = 2f64.sqrt() * 3f64.log2();
            if !(interval[0] <= oracle && oracle <= interval[1]) {
                return Err("O valor de referência ficou fora do intervalo.".into());
            }
            Ok(format!("[{:.8}, {:.8}]", interval[0], interval[1]))
        })(),
    ));
    out
}
