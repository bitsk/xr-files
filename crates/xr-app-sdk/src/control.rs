// SPDX-License-Identifier: GPL-3.0-or-later
//! xr-app-control.v1: one bounded JSON line per request/reply on a private Unix socket.
use anyhow::{ensure, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};

pub const MAX_MESSAGE_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
pub enum Protocol {
    #[serde(rename = "xr-app-control.v1")]
    V1,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request<C> {
    pub protocol: Protocol,
    pub id: Value,
    pub command: C,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Reply<S> {
    pub protocol: Protocol,
    pub id: Value,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<S>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn read_message<T: DeserializeOwned>(input: impl Read) -> Result<T> {
    let mut bytes = Vec::new();
    BufReader::new(input.take((MAX_MESSAGE_BYTES + 1) as u64))
        .read_until(b'\n', &mut bytes)
        .context("reading xr-app-control.v1 message")?;
    ensure!(
        bytes.len() <= MAX_MESSAGE_BYTES,
        "xr-app-control.v1 message exceeds 16 KiB"
    );
    ensure!(
        bytes.last() == Some(&b'\n'),
        "xr-app-control.v1 requires a newline-terminated JSON message"
    );
    serde_json::from_slice(&bytes).context("parsing xr-app-control.v1 message")
}

pub fn read_request<C: DeserializeOwned>(input: impl Read) -> Result<Request<C>> {
    let request: Request<C> = read_message(input)?;
    ensure!(
        request.id.is_null()
            || request.id.is_number()
            || request.id.as_str().is_some_and(|id| id.len() <= 128),
        "xr-app-control.v1 id must be null, a number or a string of at most 128 bytes"
    );
    Ok(request)
}

pub fn read_reply<S: DeserializeOwned>(input: impl Read) -> Result<Reply<S>> {
    let reply: Reply<S> = read_message(input)?;
    ensure!(
        (reply.ok && reply.state.is_some() && reply.error.is_none())
            || (!reply.ok && reply.state.is_none() && reply.error.is_some()),
        "xr-app-control.v1 reply has inconsistent result fields"
    );
    Ok(reply)
}

pub fn write_message(output: &mut impl Write, message: &impl Serialize) -> Result<()> {
    let mut bytes = serde_json::to_vec(message).context("encoding xr-app-control.v1 message")?;
    bytes.push(b'\n');
    ensure!(
        bytes.len() <= MAX_MESSAGE_BYTES,
        "xr-app-control.v1 message exceeds 16 KiB"
    );
    output
        .write_all(&bytes)
        .context("writing xr-app-control.v1 message")?;
    output.flush().context("flushing xr-app-control.v1 message")
}
