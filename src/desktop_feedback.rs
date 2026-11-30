// SPDX-License-Identifier: GPL-3.0-or-later
//! Bounded, asynchronous feedback through the canonical Shell component client.
use crate::app::HapticEvent;
use std::{
    os::unix::fs::FileTypeExt,
    path::PathBuf,
    sync::mpsc::{self, SyncSender},
    thread,
    time::{Duration, Instant},
};
use xr_component_ipc::Client;

use anyhow::{ensure, Context, Result};
use xr_protocols::Role;

pub struct DesktopFeedback {
    sender: Option<SyncSender<(Instant, &'static str)>>,
    worker: Option<thread::JoinHandle<Result<()>>>,
}

impl DesktopFeedback {
    pub fn connect() -> Result<Self> {
        let runtime = std::env::var_os("XDG_RUNTIME_DIR")
            .context("desktop session has no XDG_RUNTIME_DIR")?;
        Self::connect_path(PathBuf::from(runtime).join("xr-desktop/shell.sock"))
    }
    fn connect_path(socket: PathBuf) -> Result<Self> {
        match socket.metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self {
                    sender: None,
                    worker: None,
                })
            }
            metadata => ensure!(
                metadata
                    .context("stat desktop feedback socket")?
                    .file_type()
                    .is_socket(),
                "desktop feedback path is not a socket"
            ),
        }
        let (tx, rx) = mpsc::sync_channel::<(Instant, &'static str)>(1);
        let worker = thread::Builder::new()
            .name("xr-files-feedback".into())
            .spawn(move || {
                let endpoint = format!("xr-files-{}", std::process::id());
                let mut client = Client::connect(
                    &socket,
                    &endpoint,
                    Role::SpatialApplet,
                    &["core.v1", "window.v1"],
                )?;
                loop {
                    let (at, kind) = match rx.recv_timeout(Duration::from_millis(20)) {
                        Ok(event) => event,
                        Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            while let Some(packet) = client.recv(0)? {
                                if packet.message["type"] == "SessionEnding" {
                                    return Ok(());
                                }
                            }
                            continue;
                        }
                    };
                    if at.elapsed() > Duration::from_millis(100) {
                        continue;
                    }
                    let request = client.send(
                        "ApplicationFeedback",
                        serde_json::json!({"app_id":"org.openkylin.XRFiles","kind":kind}),
                        &[],
                    )?;
                    let deadline = Instant::now() + Duration::from_millis(100);
                    loop {
                        ensure!(
                            Instant::now() < deadline,
                            "desktop feedback acknowledgement timed out"
                        );
                        if let Some(packet) = client.recv(10)? {
                            if packet.message["type"] == "SessionEnding" {
                                return Ok(());
                            }
                            if packet.message["request_id"] == request {
                                ensure!(
                                    packet.message["type"] == "RequestResult",
                                    "feedback rejected: {}",
                                    packet.message
                                );
                                break;
                            }
                        }
                    }
                }
            })?;
        Ok(Self {
            sender: Some(tx),
            worker: Some(worker),
        })
    }

    pub fn emit(&mut self, events: [Option<HapticEvent>; 2]) -> Result<()> {
        if self
            .worker
            .as_ref()
            .is_some_and(|worker| worker.is_finished())
        {
            self.sender = None;
            return self
                .worker
                .take()
                .unwrap()
                .join()
                .map_err(|_| anyhow::anyhow!("desktop feedback thread panicked"))?;
        }
        let Some(tx) = &self.sender else {
            return Ok(());
        };
        let kind = if events.contains(&Some(HapticEvent::ContextMenu)) {
            "context"
        } else if events.contains(&Some(HapticEvent::HoverTick)) {
            "hover"
        } else {
            return Ok(());
        };
        match tx.try_send((Instant::now(), kind)) {
            Ok(()) | Err(mpsc::TrySendError::Full(_)) => Ok(()),
            Err(mpsc::TrySendError::Disconnected(_)) => {
                self.sender = None;
                let worker = self
                    .worker
                    .take()
                    .context("missing desktop feedback worker")?;
                worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("desktop feedback thread panicked"))?
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use xr_component_ipc::SeqPacket;

    #[test]
    fn feedback_reuses_canonical_connection_and_never_blocks_or_replays_stale_input() {
        let dir = std::env::temp_dir().join(format!("xr-files-feedback-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shell.sock");
        let listener = SeqPacket::listen(&path).unwrap();
        let (seen, received) = mpsc::channel();
        let server = thread::spawn(move || {
            let until = Instant::now() + Duration::from_secs(2);
            let connection = loop {
                if let Some(c) = listener.accept().unwrap() {
                    break c;
                }
                assert!(Instant::now() < until);
                thread::sleep(Duration::from_millis(1));
            };
            assert_eq!(
                connection.recv(1000).unwrap().unwrap().message["type"],
                "Hello"
            );
            connection.send(&serde_json::json!({"type":"Welcome","payload":{"session_generation":"test","component_id":"1","component_generation":"1"}}),&[]).unwrap();
            let first = connection.recv(1000).unwrap().unwrap().message;
            assert_eq!(first["type"], "ApplicationFeedback");
            assert_eq!(first["payload"]["kind"], "context");
            connection.send(&serde_json::json!({"type":"RequestResult","request_id":first["request_id"],"payload":{"routed":false}}),&[]).unwrap();
            seen.send(()).unwrap();
            let second = connection.recv(1000).unwrap().unwrap().message;
            assert_eq!(second["payload"]["kind"], "hover");
            seen.send(()).unwrap();
            // Withhold the second ack. The rendering thread must remain free,
            // and a stale event cannot reconnect and vibrate after the pause.
            thread::sleep(Duration::from_millis(180));
            assert!(listener.accept().unwrap().is_none());
        });
        let mut feedback = DesktopFeedback::connect_path(path).unwrap();
        feedback
            .emit([Some(HapticEvent::ContextMenu), None])
            .unwrap();
        received.recv_timeout(Duration::from_secs(2)).unwrap();
        feedback.emit([Some(HapticEvent::HoverTick), None]).unwrap();
        received.recv_timeout(Duration::from_secs(2)).unwrap();
        feedback
            .sender
            .as_ref()
            .unwrap()
            .try_send((Instant::now() - Duration::from_secs(1), "hover"))
            .unwrap();
        let start = Instant::now();
        for _ in 0..500 {
            feedback.emit([Some(HapticEvent::HoverTick), None]).unwrap();
        }
        assert!(start.elapsed() < Duration::from_millis(50));
        server.join().unwrap();
        drop(feedback);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
