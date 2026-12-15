#[path = "studio/engines.rs"]
mod engines;
#[path = "studio/native.rs"]
mod native;
#[path = "studio/view.rs"]
mod view;

use crossterm::{
    event::{
        self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent, KeyEventKind,
        KeyModifiers,
    },
    execute,
};
use engines::{Config, Engines, Job, MODELS, Message, Progress};
use native::Result;
use std::{
    io::{self, IsTerminal},
    path::{Path, PathBuf},
    process::ExitCode,
    sync::mpsc::{self, Receiver},
    thread,
    time::{Duration, Instant},
};

const INPUT_CHARS: usize = 750;
const MAX_TURNS: usize = 50;

#[derive(Debug, Default)]
struct Reply {
    status: Status,
    text: String,
}

#[derive(Debug, Default)]
enum Status {
    #[default]
    Waiting,
    Loading,
    Generating,
    Done(Duration),
    Failed(String, Duration),
}

impl Status {
    fn finished(&self) -> bool {
        matches!(self, Self::Done(_) | Self::Failed(..))
    }
}

struct Turn {
    id: u64,
    prompt: String,
    replies: [Reply; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Chat,
    Demos,
    Comparisons,
    Tests,
}

type CheckList = Vec<(&'static str, Result<String>)>;
type DemoReply = (usize, Result<(String, String)>);
struct App {
    engines: Engines,
    native_path: PathBuf,
    page: Page,
    session: u64,
    next_turn: u64,
    turns: Vec<Turn>,
    input: Vec<char>,
    cursor: usize,
    focus: usize,
    upwards: [usize; 3],
    demo_index: usize,
    demo_result: Option<DemoReply>,
    demo_work: Option<Receiver<DemoReply>>,
    comparison_index: usize,
    checks: Option<CheckList>,
    test_work: Option<Receiver<CheckList>>,
    notice: Option<String>,
}

impl App {
    fn new(config: Config, folder: &Path) -> Result<Self> {
        let native_path = config.native.clone();
        let engines = Engines::start(config, folder.join("logs"), native_path.clone())?;
        Ok(Self {
            engines,
            native_path,
            page: Page::Chat,
            session: 1,
            next_turn: 1,
            turns: Vec::new(),
            input: Vec::new(),
            cursor: 0,
            focus: 0,
            upwards: [0; 3],
            demo_index: 0,
            demo_result: None,
            demo_work: None,
            comparison_index: 0,
            checks: None,
            test_work: None,
            notice: None,
        })
    }

    fn busy(&self) -> bool {
        self.turns
            .last()
            .is_some_and(|turn| turn.replies.iter().any(|reply| !reply.status.finished()))
    }

    fn submit(&mut self, prompt: String) -> bool {
        let prompt = prompt.trim();
        if prompt.is_empty() {
            return false;
        }
        if self.busy() {
            self.notice = Some("Aguardando as respostas do turno atual.".into());
            return false;
        }
        let id = self.next_turn;
        self.next_turn += 1;
        let mut turn = Turn {
            id,
            prompt: prompt.into(),
            replies: std::array::from_fn(|_| Reply::default()),
        };
        for (model, tx) in self.engines.input.iter().enumerate() {
            let mut bytes = 0;
            let mut history = Vec::new();
            for prev in self.turns.iter().rev().take(6) {
                let reply = &prev.replies[model];
                if matches!(reply.status, Status::Done(_)) {
                    bytes += prev.prompt.len() + reply.text.len();
                    if bytes > 5600 {
                        break;
                    }
                    history.push(Message {
                        role: "assistant",
                        content: reply.text.clone(),
                    });
                    history.push(Message {
                        role: "user",
                        content: prev.prompt.clone(),
                    });
                }
            }
            history.reverse();
            if tx
                .send(Job {
                    id,
                    session: self.session,
                    prompt: prompt.into(),
                    history,
                })
                .is_err()
            {
                turn.replies[model].status =
                    Status::Failed("Motor indisponível.".into(), Duration::ZERO);
            }
        }
        self.turns.push(turn);
        if self.turns.len() > MAX_TURNS {
            self.turns.remove(0);
        }
        self.page = Page::Chat;
        self.upwards = [0; 3];
        self.notice = None;
        true
    }

    fn refresh(&mut self) {
        for update in self.engines.updates.try_iter() {
            let Some(turn) = self.turns.last_mut().filter(|t| t.id == update.id) else {
                continue;
            };
            let reply = &mut turn.replies[update.model];
            match update.progress {
                Progress::Loading => reply.status = Status::Loading,
                Progress::Generating => reply.status = Status::Generating,
                Progress::Text(text) => reply.text.push_str(&text),
                Progress::Done(elapsed) => reply.status = Status::Done(elapsed),
                Progress::Failed(err, elapsed) => reply.status = Status::Failed(err, elapsed),
            }
        }
        if let Some(work) = &self.demo_work {
            match work.try_recv() {
                Ok(result) => {
                    self.demo_result = Some(result);
                    self.demo_work = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.demo_work = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(work) = &self.test_work {
            match work.try_recv() {
                Ok(result) => {
                    self.checks = Some(result);
                    self.test_work = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.test_work = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    fn insert(&mut self, text: impl Iterator<Item = char>) {
        for c in text
            .filter(|c| !c.is_control() || matches!(c, '\n' | '\t'))
            .take(INPUT_CHARS.saturating_sub(self.input.len()))
        {
            self.input
                .insert(self.cursor, if matches!(c, '\n' | '\t') { ' ' } else { c });
            self.cursor += 1;
        }
    }

    fn launch_demo(&mut self) {
        if self.demo_work.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let path = self.native_path.clone();
        let index = self.demo_index;
        self.demo_result = None;
        self.demo_work = Some(rx);
        thread::spawn(move || {
            let _ = tx.send((index, native::demo(&path, index)));
        });
    }

    fn launch_tests(&mut self) {
        if self.test_work.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let path = self.native_path.clone();
        self.checks = None;
        self.test_work = Some(rx);
        thread::spawn(move || {
            let _ = tx.send(native::checks(&path));
        });
    }

    fn key(&mut self, key: KeyEvent) -> bool {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let ctrl = control && !alt;
        match key.code {
            KeyCode::Esc => return true,
            KeyCode::Char('c') if ctrl => return true,
            KeyCode::F(1) => self.page = Page::Chat,
            KeyCode::F(2) => self.page = Page::Demos,
            KeyCode::F(3) => self.page = Page::Comparisons,
            KeyCode::F(4) => self.page = Page::Tests,
            KeyCode::Char('n') if ctrl => {
                if self.busy() {
                    self.notice =
                        Some("Aguardando o turno atual para iniciar outra conversa.".into());
                } else {
                    self.session += 1;
                    self.turns.clear();
                    self.upwards = [0; 3];
                    self.input.clear();
                    self.cursor = 0;
                    self.page = Page::Chat;
                    self.notice = Some("Nova conversa.".into());
                }
            }
            _ => match self.page {
                Page::Chat => match key.code {
                    KeyCode::Tab => self.focus = (self.focus + 1) % 3,
                    KeyCode::BackTab => self.focus = (self.focus + 2) % 3,
                    KeyCode::PageUp => {
                        self.upwards[self.focus] = self.upwards[self.focus].saturating_add(6)
                    }
                    KeyCode::PageDown => {
                        self.upwards[self.focus] = self.upwards[self.focus].saturating_sub(6)
                    }
                    KeyCode::Home => self.cursor = 0,
                    KeyCode::End => self.cursor = self.input.len(),
                    KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
                    KeyCode::Right => self.cursor = (self.cursor + 1).min(self.input.len()),
                    KeyCode::Backspace if self.cursor > 0 => {
                        self.cursor -= 1;
                        self.input.remove(self.cursor);
                    }
                    KeyCode::Delete if self.cursor < self.input.len() => {
                        self.input.remove(self.cursor);
                    }
                    KeyCode::Enter => {
                        if self.submit(self.input.iter().collect()) {
                            self.input.clear();
                            self.cursor = 0;
                        }
                    }
                    KeyCode::Char(c) if !ctrl && (!alt || control) => {
                        self.insert(std::iter::once(c))
                    }
                    _ => {}
                },
                Page::Demos => match key.code {
                    KeyCode::Up => self.demo_index = self.demo_index.saturating_sub(1),
                    KeyCode::Down => {
                        self.demo_index = (self.demo_index + 1).min(native::DEMOS.len() - 1)
                    }
                    KeyCode::Enter => self.launch_demo(),
                    KeyCode::Char('c') => {
                        self.submit(native::DEMOS[self.demo_index].prompt.into());
                    }
                    _ => {}
                },
                Page::Comparisons => match key.code {
                    KeyCode::Up | KeyCode::Left => {
                        self.comparison_index = self.comparison_index.saturating_sub(1)
                    }
                    KeyCode::Down | KeyCode::Right => {
                        self.comparison_index =
                            (self.comparison_index + 1).min(view::CAMPAIGNS.len() - 1)
                    }
                    _ => {}
                },
                Page::Tests if key.code == KeyCode::Enter => self.launch_tests(),
                Page::Tests => {}
            },
        }
        false
    }
}

fn directory() -> Result<PathBuf> {
    Ok(std::env::current_exe()?
        .parent()
        .ok_or("Pasta do executável indisponível.")?
        .to_owned())
}

fn run(args: &[String]) -> Result<()> {
    let folder = directory()?;
    let config = Config::from_dir(&folder)?;
    if args == ["--check"] {
        let mut passed = true;
        for (name, result) in native::checks(&config.native) {
            match result {
                Ok(text) => println!("OK {name} · {text}"),
                Err(e) => {
                    eprintln!("FALHA {name} · {e}");
                    passed = false;
                }
            }
        }
        if !passed {
            return Err("Um ou mais testes falharam.".into());
        }
        return Ok(());
    }
    let mut app = App::new(config, &folder)?;
    if args.first().is_some_and(|a| a == "--chat") && args.len() > 1 {
        let mut success = true;
        for prompt in &args[1..] {
            if !app.submit(prompt.clone()) {
                return Err("Envie uma mensagem não vazia.".into());
            }
            let deadline = Instant::now() + Duration::from_secs(245);
            while app.busy() && Instant::now() < deadline {
                app.refresh();
                thread::sleep(Duration::from_millis(20));
            }
            if app.busy() {
                return Err("Tempo de espera do chat excedido.".into());
            }
            let turn = app.turns.last().ok_or("Turno ausente.")?;
            for (name, reply) in MODELS.iter().zip(&turn.replies) {
                let (status, elapsed, error) = match &reply.status {
                    Status::Done(d) => ("ok", d.as_millis(), None),
                    Status::Failed(err, d) => {
                        success = false;
                        ("erro", d.as_millis(), Some(err))
                    }
                    _ => unreachable!("resposta concluída"),
                };
                println!(
                    "{}",
                    serde_json::json!({
                        "modelo":name,"turno":turn.id,"status":status,"ms":elapsed,
                        "resposta":reply.text,"erro":error
                    })
                );
            }
        }
        if !success {
            return Err("Um ou mais modelos não responderam.".into());
        }
        return Ok(());
    }
    if !args.is_empty() {
        return Err(
            "Uso: AxonStudio.exe [--check | --chat \"primeira mensagem\" \"segunda mensagem\"]"
                .into(),
        );
    }
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err("Abra o AXON Studio no Windows Terminal ou no console.".into());
    }
    let mut terminal = ratatui::try_init()?;
    let result = (|| -> Result<()> {
        let _ = execute!(io::stdout(), EnableBracketedPaste);
        loop {
            app.refresh();
            terminal.draw(|frame| view::draw(frame, &app))?;
            if !event::poll(Duration::from_millis(85))? {
                continue;
            }
            match event::read()? {
                Event::Key(key) if key.kind != KeyEventKind::Release && app.key(key) => {
                    return Ok(());
                }
                Event::Paste(text) if app.page == Page::Chat => app.insert(text.chars()),
                _ => {}
            }
        }
    })();
    let _ = execute!(io::stdout(), DisableBracketedPaste);
    ratatui::restore();
    result
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("AXON Studio · {err}");
            if args.is_empty() && io::stdin().is_terminal() {
                eprintln!("Enter para fechar.");
                let _ = io::stdin().read_line(&mut String::new());
            }
            ExitCode::FAILURE
        }
    }
}
