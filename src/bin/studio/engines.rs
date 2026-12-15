use crate::native::{self, Native, Result};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read},
    net::{Ipv4Addr, TcpListener},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver, Sender},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub(crate) const MODELS: [&str; 3] = ["AXON", "Qwen3 0.6B", "Qwen3.5 0.8B"];
const RESPONSE_LIMIT: usize = 24 * 1024;

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Config {
    pub native: PathBuf,
    pub server: PathBuf,
    pub qwen3: PathBuf,
    pub qwen35: PathBuf,
    pub threads: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            native: "native".into(),
            server: "llama/llama-server.exe".into(),
            qwen3: "models/Qwen3-0.6B-Q8_0.gguf".into(),
            qwen35: "models/Qwen3.5-0.8B-Q8_0.gguf".into(),
            threads: 2,
        }
    }
}

impl Config {
    pub(crate) fn from_dir(root: &Path) -> Result<Self> {
        let path = root.join("axon-studio.json");
        let mut config: Self = if path.exists() {
            serde_json::from_slice(&native::read_bounded(&path, 65_536)?)?
        } else {
            Self::default()
        };
        if !(1..=16).contains(&config.threads) {
            return Err("Configuração inválida: threads deve estar entre 1 e 16.".into());
        }
        for path in [
            &mut config.native,
            &mut config.server,
            &mut config.qwen3,
            &mut config.qwen35,
        ] {
            if path.is_relative() {
                *path = root.join(&*path);
            }
        }
        Ok(config)
    }
}

#[derive(Clone, Serialize)]
pub(crate) struct Message {
    pub role: &'static str,
    pub content: String,
}

pub(crate) struct Job {
    pub id: u64,
    pub session: u64,
    pub prompt: String,
    pub history: Vec<Message>,
}

pub(crate) enum Progress {
    Loading,
    Generating,
    Text(String),
    Done(Duration),
    Failed(String, Duration),
}

pub(crate) struct Update {
    pub id: u64,
    pub model: usize,
    pub progress: Progress,
}

pub(crate) struct Engines {
    pub input: [Sender<Job>; 3],
    pub updates: Receiver<Update>,
    servers: [Arc<Qwen>; 2],
}

impl Engines {
    pub(crate) fn start(config: Config, log_dir: PathBuf, native_path: PathBuf) -> Result<Self> {
        let (report, updates) = mpsc::channel();
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(150))
            .build()?;
        let servers = [config.qwen3, config.qwen35].map(|file| {
            Arc::new(Qwen {
                executable: config.server.clone(),
                file,
                threads: config.threads,
                client: client.clone(),
                logs: log_dir.clone(),
                state: Mutex::new(ServerState::default()),
            })
        });

        let input = std::array::from_fn(|model| {
            let (input, jobs) = mpsc::channel::<Job>();
            let report = report.clone();
            if model == 0 {
                let path = native_path.clone();
                thread::spawn(move || native_worker(&path, jobs, report));
            } else {
                let server = servers[model - 1].clone();
                thread::spawn(move || {
                    for job in jobs {
                        let push = |progress| {
                            let _ = report.send(Update {
                                id: job.id,
                                model,
                                progress,
                            });
                        };
                        let start = Instant::now();
                        let result = server.answer(&job, &push);
                        push(match result {
                            Ok(()) => Progress::Done(start.elapsed()),
                            Err(e) => Progress::Failed(e.to_string(), start.elapsed()),
                        });
                    }
                });
            }
            input
        });
        Ok(Self {
            input,
            updates,
            servers,
        })
    }
}

impl Drop for Engines {
    fn drop(&mut self) {
        for server in &self.servers {
            server.close();
        }
    }
}

fn native_worker(path: &Path, jobs: Receiver<Job>, tx: Sender<Update>) {
    let model = Native::open(path);
    let mut active = model.as_ref().ok().and_then(|core| core.session().ok());
    let mut session_id = None;
    for job in jobs {
        let send = |progress| {
            tx.send(Update {
                id: job.id,
                model: 0,
                progress,
            })
            .is_ok()
        };
        let now = Instant::now();
        if !send(Progress::Generating) {
            return;
        }
        let response = match &model {
            Err(e) => Err(e.to_string().into()),
            Ok(model) => (|| {
                if session_id != Some(job.session) || active.is_none() {
                    active = Some(model.session()?);
                    session_id = Some(job.session);
                }
                let history = job
                    .history
                    .iter()
                    .rev()
                    .find(|m| m.role == "user")
                    .map_or("", |m| m.content.as_str());
                native::handle(
                    active.as_mut().ok_or("Sessão indisponível.")?,
                    path,
                    &job.prompt,
                    history,
                    job.id,
                )
            })(),
        };
        match response {
            Ok(text) => {
                if !send(Progress::Text(text)) || !send(Progress::Done(now.elapsed())) {
                    return;
                }
            }
            Err(e) => {
                if !send(Progress::Failed(e.to_string(), now.elapsed())) {
                    return;
                }
            }
        }
    }
}

struct Server {
    child: Child,
    location: Endpoint,
    log: PathBuf,
    #[cfg(windows)]
    _job: std::os::windows::io::OwnedHandle,
}

#[cfg(windows)]
fn process_job(child: &Child) -> std::io::Result<std::os::windows::io::OwnedHandle> {
    use std::{
        io,
        os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
        ptr,
    };
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };
    // No name or general access attributes. The owned handle closes with the Studio.
    let raw = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
    if raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    let job = unsafe { OwnedHandle::from_raw_handle(raw) };
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    let configured = unsafe {
        SetInformationJobObject(
            job.as_raw_handle(),
            JobObjectExtendedLimitInformation,
            (&raw const limits).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    };
    if configured == 0
        || unsafe { AssignProcessToJobObject(job.as_raw_handle(), child.as_raw_handle()) } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(job)
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Clone)]
struct Endpoint {
    url: String,
    alias: String,
}

#[derive(Default)]
struct ServerState {
    instance: Option<Server>,
    closing: bool,
}

struct Qwen {
    executable: PathBuf,
    file: PathBuf,
    threads: usize,
    logs: PathBuf,
    client: Client,
    state: Mutex<ServerState>,
}

impl Qwen {
    fn close(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.closing = true;
            state.instance.take();
        }
    }

    fn endpoint(&self, progress: &impl Fn(Progress)) -> Result<Endpoint> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| "Estado do modelo indisponível.")?;
        if state.closing {
            return Err("A sessão está encerrando.".into());
        }
        if let Some(instance) = &mut state.instance {
            if instance.child.try_wait()?.is_none() {
                return Ok(instance.location.clone());
            }
            state.instance.take();
        }
        for file in [&self.executable, &self.file] {
            if !file.is_file() {
                return Err(format!(
                    "Arquivo ausente: {}. Confira axon-studio.json.",
                    file.display()
                )
                .into());
            }
        }
        progress(Progress::Loading);
        fs::create_dir_all(&self.logs)?;
        let lease = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let port = lease.local_addr()?.port();
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let alias = format!("axon-{port}-{stamp}");
        let log = self.logs.join(format!("{alias}.log"));
        let out = File::create(&log)?;
        let err = out.try_clone()?;
        let mut command = Command::new(&self.executable);
        command
            .arg("-m")
            .arg(&self.file)
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--alias",
                &alias,
                "-ngl",
                "0",
                "-t",
                &self.threads.to_string(),
                "-tb",
                &self.threads.to_string(),
                "-np",
                "1",
                "-c",
                "8192",
                "--no-webui",
            ])
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err);
        if let Some(folder) = self.executable.parent() {
            command.current_dir(folder);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000);
        }
        drop(lease);
        let location = Endpoint {
            url: format!("http://127.0.0.1:{port}"),
            alias,
        };
        #[allow(unused_mut)]
        let mut child = command
            .spawn()
            .map_err(|e| format!("Falha ao iniciar llama-server ({e})"))?;
        #[cfg(windows)]
        let job = match process_job(&child) {
            Ok(job) => job,
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(
                    format!("Falha ao vincular o modelo ao processo do Studio ({e})").into(),
                );
            }
        };
        state.instance = Some(Server {
            child,
            location: location.clone(),
            log,
            #[cfg(windows)]
            _job: job,
        });
        drop(state);
        let deadline = Instant::now() + Duration::from_secs(85);
        while Instant::now() < deadline {
            let mut state = self
                .state
                .lock()
                .map_err(|_| "Estado do modelo indisponível.")?;
            let instance = state.instance.as_mut().ok_or("Carregamento cancelado.")?;
            if instance.child.try_wait()?.is_some() {
                return Err(format!(
                    "O modelo encerrou durante o carregamento. Log: {}",
                    instance.log.display()
                )
                .into());
            }
            drop(state);
            if self
                .client
                .get(format!("{}/v1/models", location.url))
                .timeout(Duration::from_millis(800))
                .send()
                .ok()
                .and_then(|response| response.error_for_status().ok())
                .and_then(|response| response.json::<Value>().ok())
                .and_then(|payload| payload.get("data").and_then(Value::as_array).cloned())
                .is_some_and(|data| {
                    data.iter().any(|model| {
                        model.get("id").and_then(Value::as_str) == Some(&location.alias)
                    })
                })
            {
                return Ok(location);
            }
            thread::sleep(Duration::from_millis(200));
        }
        if let Ok(mut state) = self.state.lock() {
            state.instance.take();
        }
        Err("Tempo de carga excedido. Verifique os logs e tente novamente.".into())
    }

    fn answer(&self, job: &Job, progress: &impl Fn(Progress)) -> Result<()> {
        let endpoint = self.endpoint(progress)?;
        let mut messages = vec![Message {
            role: "system",
            content:
                "Responda em português quando o usuário escrever em português. Seja claro e direto."
                    .into(),
        }];
        messages.extend(job.history.iter().cloned());
        messages.push(Message {
            role: "user",
            content: job.prompt.clone(),
        });
        progress(Progress::Generating);
        let response = self
            .client
            .post(format!("{}/v1/chat/completions", endpoint.url))
            .json(&json!({
                "model":endpoint.alias, "messages":messages, "stream":true,
                "max_tokens":384, "temperature":0.3,
                "chat_template_kwargs":{"enable_thinking":false}
            }))
            .send()?;
        if !response.status().is_success() {
            let status = response.status();
            let mut body = String::new();
            let _ = response.take(2048).read_to_string(&mut body);
            return Err(format!("llama.cpp {status}: {}", clean(body.trim())).into());
        }
        consume_stream(BufReader::new(response), |s| progress(Progress::Text(s)))
    }
}

fn clean(value: &str) -> String {
    value
        .chars()
        .filter(|c| !c.is_control() || matches!(*c, '\n' | '\t'))
        .collect()
}

fn consume_stream(mut input: impl BufRead, mut emit: impl FnMut(String)) -> Result<()> {
    let mut text_bytes = 0;
    let mut line = String::new();
    loop {
        line.clear();
        let bytes = (&mut input).take(65_537).read_line(&mut line)?;
        if bytes == 0 {
            return Err("O stream foi fechado antes da confirmação de término.".into());
        }
        if bytes > 65_536 {
            return Err("Resposta acima do limite por evento.".into());
        }
        let Some(data) = line.trim_end().strip_prefix("data:").map(str::trim_start) else {
            continue;
        };
        if data == "[DONE]" {
            if text_bytes == 0 {
                return Err("O modelo encerrou sem conteúdo textual.".into());
            }
            return Ok(());
        }
        let payload: Value = serde_json::from_str(data)?;
        if let Some(error) = payload.pointer("/error/message").and_then(Value::as_str) {
            return Err(clean(error).into());
        }
        if let Some(chunk) = payload
            .pointer("/choices/0/delta/content")
            .and_then(Value::as_str)
        {
            let cleaned = clean(chunk);
            text_bytes += cleaned.len();
            if text_bytes > RESPONSE_LIMIT {
                return Err("Resposta acima do limite de exibição.".into());
            }
            if !cleaned.is_empty() {
                emit(cleaned);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_requires_visible_content_and_an_explicit_end() {
        let input = &b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"internal\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n"[..];
        let mut chunks = Vec::new();
        consume_stream(input, |chunk| chunks.push(chunk)).unwrap();
        assert_eq!(chunks, ["ok"]);
        assert!(consume_stream(&b"data: [DONE]\n"[..], |_| {}).is_err());
        assert!(
            consume_stream(
                &b"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n"[..],
                |_| {}
            )
            .is_err()
        );
    }
}
