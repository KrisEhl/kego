//! Client of the GPU lateral-rebuild service (`rebuild_server.py`) over a Unix socket.
//!
//! Each engine thread keeps its own connection; a failed request drops it (the next one
//! reconnects) and is treated as "no rebuild found", so the walk never depends on the service.

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;

use serde::{Deserialize, Serialize};

use crate::arithmetic::Value;

thread_local! {
    static CONNECTION: RefCell<Option<(BufReader<UnixStream>, UnixStream)>> = const { RefCell::new(None) };
}

#[derive(Serialize)]
struct Request<'a> {
    limit: Value,
    target: Value,
    max_cost: usize,
    available: &'a [Value],
    seed: u64,
}

#[derive(Deserialize)]
struct Response {
    cost: Option<usize>,
    values: Vec<Value>,
}

/// Values to add so that `target` is rebuilt from `available` in at most `max_cost` instructions
/// (counting `target`), with that cost; `None` when the service found nothing or failed.
pub fn rebuild(
    socket: &str,
    available: &[Value],
    target: Value,
    max_cost: usize,
    limit: Value,
    seed: u64,
) -> Option<(usize, Vec<Value>)> {
    CONNECTION.with(|cell| {
        let mut connection = cell.borrow_mut();
        if connection.is_none() {
            let stream = UnixStream::connect(socket).ok()?;
            *connection = Some((BufReader::new(stream.try_clone().ok()?), stream));
        }
        let request = Request {
            limit,
            target,
            max_cost,
            available,
            seed,
        };
        let answer = (|| {
            let (reader, writer) = connection.as_mut()?;
            let mut line = serde_json::to_string(&request).ok()?;
            line.push('\n');
            writer.write_all(line.as_bytes()).ok()?;
            let mut reply = String::new();
            reader.read_line(&mut reply).ok()?;
            serde_json::from_str::<Response>(&reply).ok()
        })();
        match answer {
            Some(response) => response.cost.map(|cost| (cost, response.values)),
            None => {
                *connection = None;
                None
            }
        }
    })
}
