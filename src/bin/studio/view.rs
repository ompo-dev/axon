use crate::{App, Page, Reply, Status, engines::MODELS, native::DEMOS};
use ratatui::{
    Frame,
    layout::{Constraint, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Cell, List, ListItem, Padding, Paragraph, Row, Table, Wrap},
};

const BG: Color = Color::Rgb(15, 23, 35);
const PANEL: Color = Color::Rgb(22, 32, 48);
const BORDER: Color = Color::Rgb(51, 65, 85);
const TEXT: Color = Color::Rgb(226, 232, 240);
const MUTED: Color = Color::Rgb(148, 163, 184);
const ACCENT: Color = Color::Rgb(96, 165, 250);
const GREEN: Color = Color::Rgb(74, 222, 128);
const AMBER: Color = Color::Rgb(251, 191, 36);
const RED: Color = Color::Rgb(248, 113, 113);
const ACTIVE: Color = Color::Rgb(30, 58, 100);
const ENGINES: [Color; 3] = [ACCENT, Color::Rgb(94, 234, 212), Color::Rgb(196, 181, 253)];

pub(crate) struct Campaign {
    title: &'static str,
    scope: &'static str,
    source: &'static str,
    rows: &'static [(&'static str, [&'static str; 3])],
}

pub(crate) const CAMPAIGNS: [Campaign; 3] = [
    Campaign {
        title: "Geometria · 60 casos",
        scope: "Mesmo conjunto, AXON estruturado e Qwen compactos em CPU. As medianas incluem as interfaces locais.",
        source: "AXON §14.151 · relatório de 15/12/2026",
        rows: &[
            ("Acertos", ["60/60", "16/60", "16/60"]),
            ("Segmento", ["12/12", "3/12", "3/12"]),
            ("Triângulo", ["12/12", "3/12", "1/12"]),
            ("Polígono", ["12/12", "1/12", "3/12"]),
            ("Índices independentes", ["12/12", "2/12", "3/12"]),
            ("Restrição local", ["12/12", "7/12", "6/12"]),
            ("Mediana por caso", ["0,0298 ms", "289,10 ms", "662,27 ms"]),
        ],
    },
    Campaign {
        title: "ScoNe · 96 casos",
        scope: "Negação em amostra pareada. O AXON é o Scoped verificado. O contador RAPL mede o pacote da CPU em unidades comparativas.",
        source: "AXON §14.150 · amostra de referência de 15/12/2026",
        rows: &[
            ("Acertos", ["48/96", "48/96", "53/96"]),
            ("Mediana por caso", ["0,0752 ms", "—", "331,15 ms"]),
            ("RAPL por caso", ["516.139", "—", "6.111.463.270"]),
        ],
    },
    Campaign {
        title: "Cognitivo · 104 casos",
        scope: "Campanha com negação, relações, esclarecimento e consulta CSV. Cada linha tem seu próprio denominador.",
        source: "AXON §14.149 · revisão 82750bd · 15/12/2026",
        rows: &[
            ("Negação", ["14/36", "11/36", "16/36"]),
            ("Raciocínio relacional", ["24/24", "4/24", "4/24"]),
            ("Esclarecimento", ["24/24", "15/24", "15/24"]),
            ("Aritmética sobre CSV", ["20/20", "2/20", "0/20"]),
        ],
    },
];

fn panel(title: impl std::fmt::Display, color: Color) -> Block<'static> {
    Block::bordered()
        .border_type(BorderType::Rounded)
        .title(Span::styled(
            format!(" {title} "),
            Style::new().fg(color).add_modifier(Modifier::BOLD),
        ))
        .border_style(Style::new().fg(BORDER))
        .style(Style::new().fg(TEXT).bg(PANEL))
        .padding(Padding::horizontal(1))
}

fn status(reply: &Reply) -> (String, Color) {
    match &reply.status {
        Status::Waiting => ("Aguardando".into(), MUTED),
        Status::Loading => ("Carregando modelo".into(), AMBER),
        Status::Generating => ("Respondendo".into(), ACCENT),
        Status::Done(time) => (
            format!("Concluído · {:.0} ms", time.as_secs_f64() * 1000.0),
            GREEN,
        ),
        Status::Failed(_, time) => (
            format!("Falha · {:.0} ms", time.as_secs_f64() * 1000.0),
            RED,
        ),
    }
}

pub(crate) fn draw(frame: &mut Frame, app: &App) {
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::new().bg(BG).fg(TEXT)), area);
    if area.width < 43 || area.height < 13 {
        frame.render_widget(
            Paragraph::new(
                "AXON Studio\nAmplie a janela para usar o painel.\nEsc fecha o aplicativo.",
            )
            .wrap(Wrap { trim: true }),
            area,
        );
        return;
    }
    let [header, navigation, body, footer] = Layout::vertical([
        Constraint::Length(2),
        Constraint::Length(2),
        Constraint::Min(7),
        Constraint::Length(1),
    ])
    .areas(area);
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                " AXON STUDIO",
                Style::new().fg(TEXT).add_modifier(Modifier::BOLD),
            ),
            Span::styled("  ·  Windows local", Style::new().fg(MUTED)),
        ])),
        header,
    );
    let labels = [
        (Page::Chat, "F1 Chat"),
        (Page::Demos, "F2 Demos"),
        (Page::Comparisons, "F3 Comparativos"),
        (Page::Tests, "F4 Testes"),
    ];
    let tabs = labels
        .into_iter()
        .map(|(page, title)| {
            let style = if app.page == page {
                Style::new()
                    .bg(ACTIVE)
                    .fg(TEXT)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::new().fg(MUTED)
            };
            Span::styled(format!(" {title} "), style)
        })
        .collect::<Vec<_>>();
    frame.render_widget(Paragraph::new(Line::from(tabs)), navigation);
    match app.page {
        Page::Chat => chat(frame, body, app),
        Page::Demos => demos(frame, body, app),
        Page::Comparisons => compare(frame, body, app),
        Page::Tests => tests(frame, body, app),
    }
    let keys = match app.page {
        Page::Chat => {
            if area.width >= 86 {
                "Enter enviar   Tab painel   PgUp/PgDn histórico   Ctrl+N novo chat   Esc sair"
            } else {
                "Enter enviar · Tab painel · PgUp/PgDn · Esc sair"
            }
        }
        Page::Demos => "↑↓ escolher · Enter executar · C comparar · Esc sair",
        Page::Comparisons => "← → campanha · Esc sair",
        Page::Tests => "Enter executar bateria nativa · Esc sair",
    };
    frame.render_widget(
        Paragraph::new(format!(" {}", app.notice.as_deref().unwrap_or(keys)))
            .style(Style::new().fg(MUTED)),
        footer,
    );
}

fn chat(frame: &mut Frame, area: Rect, app: &App) {
    let [transcript, entry] =
        Layout::vertical([Constraint::Min(4), Constraint::Length(3)]).areas(area);
    if transcript.width >= 96 {
        let areas = Layout::horizontal([
            Constraint::Fill(1),
            Constraint::Fill(1),
            Constraint::Fill(1),
        ])
        .split(transcript);
        for (index, &rect) in areas.iter().enumerate() {
            engine(frame, rect, app, index, false);
        }
    } else {
        engine(frame, transcript, app, app.focus, true);
    }
    let block = panel("Enviar aos três", ACCENT);
    let inner = block.inner(entry);
    let width = usize::from(inner.width);
    let mut offset = app.cursor;
    let mut cursor_width = 0;
    while offset > 0 {
        let c = app.input[offset - 1];
        let w = Line::raw(c.to_string()).width();
        if cursor_width + w >= width {
            break;
        }
        offset -= 1;
        cursor_width += w;
    }
    let text: String = app.input[offset..].iter().collect();
    if text.is_empty() && app.input.is_empty() {
        frame.render_widget(
            Paragraph::new("Escreva uma mensagem…")
                .style(Style::new().fg(MUTED))
                .block(block),
            entry,
        );
    } else {
        frame.render_widget(Paragraph::new(text).block(block), entry);
    }
    if inner.width > 0 {
        frame.set_cursor_position((inner.x + cursor_width as u16, inner.y));
    }
}

fn engine(frame: &mut Frame, area: Rect, app: &App, model: usize, compact: bool) {
    let color = ENGINES[model];
    let name = if compact {
        format!("{} · {} de 3 · Tab alterna", MODELS[model], model + 1)
    } else {
        MODELS[model].into()
    };
    let mut base = panel(name, color);
    if model == app.focus {
        base = base.border_style(Style::new().fg(color));
    }
    let [banner, messages] =
        Layout::vertical([Constraint::Length(2), Constraint::Min(1)]).areas(base.inner(area));
    frame.render_widget(base, area);
    let (summary, state) = app
        .turns
        .last()
        .map_or(("Pronto para receber".into(), MUTED), |turn| {
            status(&turn.replies[model])
        });
    frame.render_widget(
        Paragraph::new(summary).style(Style::new().fg(state)),
        banner,
    );

    let mut lines = Vec::new();
    if app.turns.is_empty() {
        let hint = if model == 0 {
            "Diálogo nativo com memória de sessão. Experimente «Lembre que…» ou abra F2."
        } else {
            "GGUF local. O peso é carregado quando você envia a primeira mensagem."
        };
        lines.push(Line::styled(hint, Style::new().fg(MUTED)));
    }
    for turn in &app.turns {
        lines.push(Line::styled(
            "Você",
            Style::new().fg(MUTED).add_modifier(Modifier::BOLD),
        ));
        lines.extend(turn.prompt.lines().map(Line::raw));
        lines.push(Line::styled(
            MODELS[model],
            Style::new().fg(color).add_modifier(Modifier::BOLD),
        ));
        let reply = &turn.replies[model];
        if reply.text.is_empty() && !reply.status.finished() {
            lines.push(Line::styled("…", Style::new().fg(MUTED)));
        } else {
            lines.extend(reply.text.lines().map(Line::raw));
        }
        if let Status::Failed(error, _) = &reply.status {
            lines.extend(
                error
                    .lines()
                    .map(|line| Line::styled(line, Style::new().fg(RED))),
            );
        }
        lines.push(Line::default());
    }
    let widget = Paragraph::new(lines).wrap(Wrap { trim: false });
    let bottom = widget
        .line_count(messages.width)
        .saturating_sub(usize::from(messages.height));
    let offset = bottom
        .saturating_sub(app.upwards[model])
        .min(usize::from(u16::MAX));
    frame.render_widget(widget.scroll((offset as u16, 0)), messages);
}

fn demos(frame: &mut Frame, area: Rect, app: &App) {
    let columns = if area.width >= 90 {
        Layout::horizontal([Constraint::Length(32), Constraint::Min(1)]).split(area)
    } else {
        Layout::vertical([Constraint::Length(7), Constraint::Min(1)]).split(area)
    };
    let items = DEMOS.iter().enumerate().map(|(i, demo)| {
        let selected = app.demo_index == i;
        let label = format!("{} {}", if selected { "›" } else { " " }, demo.name);
        let style = if selected {
            Style::new()
                .bg(ACTIVE)
                .fg(TEXT)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::new().fg(MUTED)
        };
        ListItem::new(label).style(style)
    });
    frame.render_widget(
        List::new(items).block(panel("Demonstrações", ACCENT)),
        columns[0],
    );
    let selected = &DEMOS[app.demo_index];
    let mut lines = vec![Line::raw(selected.description), Line::default()];
    if let Some((_, result)) = app
        .demo_result
        .as_ref()
        .filter(|(i, _)| *i == app.demo_index)
    {
        match result {
            Ok((result, detail)) => {
                lines.extend(
                    result
                        .lines()
                        .map(|line| Line::styled(line, Style::new().fg(GREEN))),
                );
                lines.push(Line::default());
                lines.extend(detail.lines().map(Line::raw));
            }
            Err(e) => lines.push(Line::styled(e.to_string(), Style::new().fg(RED))),
        }
    } else if app.demo_work.is_some() {
        lines.push(Line::styled("Executando…", Style::new().fg(AMBER)));
    } else {
        lines.push(Line::styled(
            "Enter executa no AXON. C envia o enunciado ao chat triplo.",
            Style::new().fg(MUTED),
        ));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: true })
            .block(panel(selected.name, ACCENT)),
        columns[1],
    );
}

fn compare(frame: &mut Frame, area: Rect, app: &App) {
    let campaign = &CAMPAIGNS[app.comparison_index];
    let block = panel(
        format!(
            "{} · {}/{}",
            campaign.title,
            app.comparison_index + 1,
            CAMPAIGNS.len()
        ),
        ACCENT,
    );
    let [description, rows, source] = Layout::vertical([
        Constraint::Length(3),
        Constraint::Min(1),
        Constraint::Length(2),
    ])
    .areas(block.inner(area));
    frame.render_widget(block, area);
    frame.render_widget(
        Paragraph::new(campaign.scope).wrap(Wrap { trim: true }),
        description,
    );
    let header = if area.width >= 77 {
        ["Métrica", "AXON", "Qwen3 0.6B", "Qwen3.5 0.8B"]
    } else {
        ["Métrica", "AXON", "Qwen3", "Qwen3.5"]
    };
    let data = campaign.rows.iter().map(|(label, metrics)| {
        Row::new(
            std::iter::once(Cell::from(*label))
                .chain(metrics.iter().map(|v| Cell::from(*v)))
                .collect::<Vec<_>>(),
        )
    });
    frame.render_widget(
        Table::new(
            data,
            [
                Constraint::Fill(2),
                Constraint::Fill(1),
                Constraint::Fill(1),
                Constraint::Fill(1),
            ],
        )
        .header(Row::new(header).style(Style::new().fg(ACCENT).add_modifier(Modifier::BOLD)))
        .column_spacing(1),
        rows,
    );
    frame.render_widget(
        Paragraph::new(campaign.source)
            .style(Style::new().fg(MUTED))
            .wrap(Wrap { trim: true }),
        source,
    );
}

fn tests(frame: &mut Frame, area: Rect, app: &App) {
    let mut lines = Vec::new();
    if let Some(results) = &app.checks {
        let passed = results.iter().filter(|(_, result)| result.is_ok()).count();
        lines.push(Line::styled(
            format!(
                "{passed}/{} verificações passaram nesta execução.",
                results.len()
            ),
            Style::new().fg(if passed == results.len() { GREEN } else { RED }),
        ));
        for (name, result) in results {
            let (mark, color, detail) = match result {
                Ok(value) => ("OK", GREEN, value.as_str().replace('\n', " ")),
                Err(e) => ("FALHA", RED, e.to_string()),
            };
            lines.push(Line::default());
            lines.push(Line::from(vec![
                Span::styled(format!("{mark} · "), Style::new().fg(color)),
                Span::raw(*name),
            ]));
            lines.push(Line::styled(detail, Style::new().fg(MUTED)));
        }
    } else if app.test_work.is_some() {
        lines.push(Line::styled(
            "Executando a bateria nativa…",
            Style::new().fg(AMBER),
        ));
    } else {
        lines.push(Line::raw("Enter executa cinco verificações reais do AXON."));
        lines.push(Line::styled(
            "Geometria, matrizes, memória, Koszul e cotas diádicas.",
            Style::new().fg(MUTED),
        ));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: true })
            .block(panel("Testes nativos", ACCENT)),
        area,
    );
}

#[cfg(test)]
mod contract {
    use super::*;
    use crate::engines::Config;
    use ratatui::{Terminal, backend::TestBackend};
    use std::path::Path;

    fn rendered(app: &App, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|frame| draw(frame, app)).unwrap();
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|cell| cell.symbol())
            .collect()
    }

    #[test]
    fn wide_chat_has_three_engines_and_compact_chat_preserves_selection() {
        let mut app = App::new(Config::default(), Path::new(".")).unwrap();
        let wide = rendered(&app, 120, 30);
        assert!(
            wide.contains("AXON") && wide.contains("Qwen3 0.6B") && wide.contains("Qwen3.5 0.8B")
        );
        app.focus = 2;
        assert!(rendered(&app, 64, 20).contains("Qwen3.5 0.8B · 3 de 3"));
        app.page = Page::Comparisons;
        assert!(rendered(&app, 120, 30).contains("60/60"));
        app.page = Page::Tests;
        assert!(rendered(&app, 64, 20).contains("verificações reais"));
    }
}
