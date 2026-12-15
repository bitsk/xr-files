// SPDX-License-Identifier: GPL-3.0-or-later
//! Local xr-app-control.v1 endpoint for the spatial file manager.
use crate::app::{SpatialFilesApp, StatusSnapshot, ViewMode};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    env, fs, io,
    os::unix::{
        fs::{FileTypeExt, PermissionsExt},
        io::AsRawFd,
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
        Arc,
    },
    thread,
    time::Duration,
};
use xr_app_sdk::control::{read_reply, read_request, write_message, Protocol, Reply, Request};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum ControlCommand {
    Status,
    Open { path: String },
    Search { query: String },
    SetView { view: ViewMode },
    Mkdir { name: String },
    Rename { name: String },
    Trash,
    Undo,
    Up,
    Recenter,
    Quit,
}

type ControlReply = Reply<StatusSnapshot>;

struct PendingRequest {
    id: Value,
    command: ControlCommand,
    reply_tx: SyncSender<ControlReply>,
}

pub struct ControlServer {
    socket_path: PathBuf,
    _owner: fs::File,
    terminate: Arc<AtomicBool>,
    rx: Receiver<PendingRequest>,
    worker_error: Receiver<anyhow::Error>,
    stopping: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
    pub(crate) wake: crate::wake::Wake,
}

impl Drop for ControlServer {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        if let Err(error) = UnixStream::connect(&self.socket_path) {
            eprintln!("waking control listener during shutdown: {error}");
        }
        if let Some(worker) = self.worker.take() {
            if worker.join().is_err() {
                eprintln!("control listener panicked during shutdown");
            }
        }
        if let Err(error) = fs::remove_file(&self.socket_path) {
            eprintln!("removing control socket during shutdown: {error}");
        }
    }
}

pub fn default_socket_path() -> PathBuf {
    let base = env::var_os("XR_OPENXR_RUNTIME_DIR")
        .or_else(|| env::var_os("XDG_RUNTIME_DIR"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .map(|p| p.join("xr-files"))
        .unwrap_or_else(|| {
            // SAFETY: geteuid is thread-safe and cannot fail.
            let uid = unsafe { libc::geteuid() };
            env::temp_dir().join(format!("xr-files-{uid}"))
        });
    base.join("control.sock")
}

impl ControlServer {
    pub fn bind_default() -> Result<Self> {
        Self::bind(&default_socket_path())
    }

    pub fn bind(socket_path: &Path) -> Result<Self> {
        let parent = socket_path
            .parent()
            .context("control socket needs a directory")?;
        fs::create_dir_all(parent)?;
        fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
        // Retain ownership through the listener's shutdown and pathname removal.
        let owner = fs::File::open(parent)?;
        if unsafe { libc::flock(owner.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } < 0 {
            return Err(io::Error::last_os_error())
                .context("acquiring xr-files control endpoint ownership");
        }
        match fs::symlink_metadata(socket_path) {
            Ok(meta) => {
                ensure!(
                    meta.file_type().is_socket(),
                    "control endpoint is not a Unix socket"
                );
                match UnixStream::connect(socket_path) {
                    Ok(live) => {
                        exchange(live, ControlCommand::Status)
                            .context("probing active control listener")?;
                        bail!("xr-files control endpoint is already running")
                    }
                    Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
                        fs::remove_file(socket_path)?
                    }
                    Err(err) => return Err(err).context("probing xr-files control endpoint"),
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err).context("inspecting xr-files control endpoint"),
        }
        let listener = UnixListener::bind(socket_path)
            .with_context(|| format!("binding control socket {}", socket_path.display()))?;
        fs::set_permissions(socket_path, fs::Permissions::from_mode(0o600))?;
        let (tx, rx) = mpsc::channel::<PendingRequest>();
        let (error_tx, worker_error) = mpsc::sync_channel(1);
        let stopping = Arc::new(AtomicBool::new(false));
        let stop = stopping.clone();
        let wake = crate::wake::Wake::default();
        let worker_wake = wake.clone();
        let worker = thread::Builder::new()
            .name("xr-files-ctl".into())
            .spawn(move || {
                if let Err(error) = accept_loop(listener, tx, worker_wake.clone(), stop) {
                    if let Err(disconnected) = error_tx.send(error) {
                        eprintln!(
                            "control listener stopped after application exit: {disconnected}"
                        );
                    }
                    worker_wake.notify();
                }
            })?;
        Ok(Self {
            socket_path: socket_path.to_path_buf(),
            _owner: owner,
            terminate: Arc::new(AtomicBool::new(false)),
            rx,
            worker_error,
            stopping,
            worker: Some(worker),
            wake,
        })
    }

    pub fn handle_termination(&self) -> Result<()> {
        let terminate = Arc::clone(&self.terminate);
        let wake = self.wake.clone();
        ctrlc::set_handler(move || {
            terminate.store(true, Ordering::Release);
            wake.notify();
        })
        .context("installing xr-files termination handler")
    }

    pub fn poll_and_apply(&self, app: &mut SpatialFilesApp) -> Result<bool> {
        if let Ok(error) = self.worker_error.try_recv() {
            return Err(error).context("xr-files control listener failed");
        }
        if self.terminate.load(Ordering::Acquire) {
            app.request_shutdown();
        }
        let mut changed = false;
        while let Ok(request) = self.rx.try_recv() {
            let updates_scene = !matches!(request.command, ControlCommand::Status);
            let reply = execute_command(app, request.id, request.command);
            changed |= updates_scene && reply.ok;
            request
                .reply_tx
                .send(reply)
                .context("replying to control request")?;
        }
        Ok(changed)
    }
}

fn accept_loop(
    listener: UnixListener,
    queue: mpsc::Sender<PendingRequest>,
    wake: crate::wake::Wake,
    stopping: Arc<AtomicBool>,
) -> Result<()> {
    for incoming in listener.incoming() {
        let mut stream = incoming.context("accepting control connection")?;
        if stopping.load(Ordering::Acquire) {
            return Ok(());
        }
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        let request = match read_request::<ControlCommand>(&stream) {
            Ok(request) => request,
            Err(error) => {
                write_message(
                    &mut stream,
                    &ControlReply {
                        protocol: Protocol::V1,
                        id: Value::Null,
                        ok: false,
                        state: None,
                        error: Some(error.to_string()),
                    },
                )?;
                continue;
            }
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        queue
            .send(PendingRequest {
                id: request.id,
                command: request.command,
                reply_tx,
            })
            .context("queuing xr-files control command")?;
        wake.notify();
        let reply = reply_rx
            .recv_timeout(Duration::from_secs(3))
            .context("waiting for xr-files control command")?;
        write_message(&mut stream, &reply)?;
    }
    Ok(())
}

fn execute_command(app: &mut SpatialFilesApp, id: Value, cmd: ControlCommand) -> ControlReply {
    let outcome: Result<()> = (|| {
        match cmd {
            ControlCommand::Status => {}
            ControlCommand::Open { path } => {
                let p = PathBuf::from(&path);
                ensure!(
                    p.is_absolute() || path == "trash://",
                    "open 需要绝对路径或 trash://"
                );
                if path == "trash://" || p.is_dir() {
                    app.navigate_to(path);
                } else if p.exists() {
                    if let Some(parent) = p.parent() {
                        app.navigate_to(parent.to_string_lossy().into_owned());
                    }
                    if let Some((idx, _)) = app
                        .all_entries
                        .iter()
                        .enumerate()
                        .find(|(_, e)| e.path == p)
                    {
                        app.select_single(idx);
                        app.quick_look_open = true;
                    }
                } else {
                    bail!("目标路径不存在: {path}");
                }
            }
            ControlCommand::Search { query } => {
                ensure!(!query.contains('\0'), "搜索内容不能包含空字符");
                app.set_search_query(query);
            }
            ControlCommand::SetView { view } => app.set_view_mode(view),
            ControlCommand::Mkdir { name } => {
                app.create_folder_named(&name)?;
            }
            ControlCommand::Rename { name } => {
                app.rename_selected(&name)?;
            }
            ControlCommand::Trash => {
                app.trash_or_restore_selected()?;
            }
            ControlCommand::Undo => {
                app.undo_last()?;
            }
            ControlCommand::Up => app.navigate_up(),
            ControlCommand::Recenter => app.request_recenter(),
            ControlCommand::Quit => app.request_shutdown(),
        }
        Ok(())
    })();

    match outcome {
        Ok(()) => ControlReply {
            protocol: Protocol::V1,
            id,
            ok: true,
            state: Some(app.status_snapshot()),
            error: None,
        },
        Err(err) => ControlReply {
            protocol: Protocol::V1,
            id,
            ok: false,
            state: None,
            error: Some(err.to_string()),
        },
    }
}

fn send_command(socket_path: &Path, command: ControlCommand) -> Result<Reply<Value>> {
    let stream = UnixStream::connect(socket_path)
        .with_context(|| format!("connecting to {}", socket_path.display()))?;
    exchange(stream, command)
}

fn exchange(mut stream: UnixStream, command: ControlCommand) -> Result<Reply<Value>> {
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    stream.set_write_timeout(Some(Duration::from_secs(3)))?;
    let request = Request {
        protocol: Protocol::V1,
        id: Value::String("xr-files-cli".into()),
        command,
    };
    write_message(&mut stream, &request)?;
    let reply: Reply<Value> = read_reply(&stream)?;
    ensure!(
        reply.id == request.id,
        "control reply id does not match request"
    );
    Ok(reply)
}

/// CLI input is an application command; the socket always carries the strict SDK envelope.
pub fn send_raw_command(socket_path: &Path, raw_json: &str) -> Result<String> {
    let command = serde_json::from_str(raw_json).context("parsing xr-files CLI command")?;
    serde_json::to_string(&send_command(socket_path, command)?)
        .context("encoding xr-files CLI reply")
}

pub fn try_forward_open_to_existing(path: &Path) -> Result<bool> {
    let socket = default_socket_path();
    let stream = match UnixStream::connect(&socket) {
        Ok(stream) => stream,
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
            ) =>
        {
            return Ok(false)
        }
        Err(err) => return Err(err).context("connecting to existing xr-files instance"),
    };
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()?.join(path)
    };
    let response = exchange(
        stream,
        ControlCommand::Open {
            path: absolute.to_string_lossy().into_owned(),
        },
    )?;
    if let Some(error) = response.error {
        bail!("forwarding xr-files open failed: {error}");
    }
    Ok(true)
}
