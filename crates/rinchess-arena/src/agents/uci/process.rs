//! A child process that is spoken to in lines.
//!
//! Engines are not trusted to behave. Three threads per process keep the arena
//! from ever blocking on a pipe:
//!
//! - one reads standard output into a bounded queue, always, whether or not
//!   anyone is waiting, so an engine can never fill the pipe and stall;
//! - one reads standard error and keeps only its end;
//! - one writes commands, so an engine that does not read cannot stall the
//!   arena either.
//!
//! Everything that waits has a deadline and notices when the experiment is
//! interrupted. Memory is bounded no matter how much an engine writes.

use rinchess_search::SearchControl;
use rustix::process::{Pid, Signal, WaitId, WaitIdOptions, kill_process_group, waitid};
use std::collections::VecDeque;
use std::ffi::OsStr;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// Longer lines are cut off.
const MAX_LINE_BYTES: usize = 1 << 16;
/// Unread lines beyond this number are dropped, search progress first.
const MAX_QUEUED_LINES: usize = 1024;
/// The part of standard error that is kept.
const MAX_STDERR_BYTES: usize = 1 << 14;
/// The conversation that is kept for diagnosis.
const MAX_TRANSCRIPT_LINES: usize = 100;
const MAX_TRANSCRIPT_LINE_CHARS: usize = 300;
/// How often a waiting thread checks for an interruption.
const POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Why no line was received.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReceiveError {
    /// The deadline passed.
    Timeout,
    /// The process ended or closed its output.
    Closed,
    /// The experiment is being interrupted.
    Cancelled,
}

#[derive(Default)]
struct Queue {
    lines: VecDeque<String>,
    closed: bool,
}

/// Lines from the reader thread.
#[derive(Default)]
struct Mailbox {
    queue: Mutex<Queue>,
    changed: Condvar,
}

/// Locks even if another thread panicked while holding the lock. The data here
/// is valid after every single operation.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Mailbox {
    fn push(&self, line: String) {
        let mut queue = lock(&self.queue);
        if queue.lines.len() >= MAX_QUEUED_LINES {
            // Progress reports are superseded by later ones. The oldest is
            // practically always at the front, so the search is short.
            let index = queue.lines.iter().position(|line| line.starts_with("info"));
            queue.lines.remove(index.unwrap_or(0));
        }
        queue.lines.push_back(line);
        self.changed.notify_one();
    }

    fn close(&self) {
        lock(&self.queue).closed = true;
        self.changed.notify_one();
    }

    fn receive(&self, deadline: Instant, cancel: &SearchControl) -> Result<String, ReceiveError> {
        let mut queue = lock(&self.queue);
        loop {
            // Checked first: a flood of lines must not postpone the deadline.
            let left = deadline.saturating_duration_since(Instant::now());
            if cancel.is_stopped() {
                return Err(ReceiveError::Cancelled);
            }
            if left.is_zero() {
                return Err(ReceiveError::Timeout);
            }
            if let Some(line) = queue.lines.pop_front() {
                return Ok(line);
            }
            if queue.closed {
                return Err(ReceiveError::Closed);
            }
            queue = self
                .changed
                .wait_timeout(queue, left.min(POLL_INTERVAL))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

/// A running engine.
pub(super) struct EngineProcess {
    child: Child,
    /// Set once the exit status was collected. The process identifier may then
    /// belong to someone else and must not be used.
    status: Option<ExitStatus>,
    commands: Option<Sender<String>>,
    mailbox: Arc<Mailbox>,
    stderr: Arc<Mutex<VecDeque<u8>>>,
    transcript: VecDeque<String>,
    cancel: SearchControl,
    quit_timeout: Duration,
}

impl EngineProcess {
    /// Starts an executable directly, without a shell.
    pub(super) fn spawn(
        command: &Path,
        args: &[impl AsRef<OsStr>],
        directory: Option<&Path>,
        cancel: SearchControl,
        quit_timeout: Duration,
    ) -> io::Result<Self> {
        let mut builder = Command::new(command);
        builder
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // A group of its own: Ctrl-C reaches only the arena, which then
            // ends its engines in order, and a wrapper script can be killed
            // together with the engine it started.
            .process_group(0);
        if let Some(directory) = directory {
            builder.current_dir(directory);
        }
        let mut child = builder.spawn()?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr_pipe = child.stderr.take();
        let (commands, queue) = channel();
        // From here on, dropping the value ends the process, also if a thread
        // cannot be started.
        let process = Self {
            child,
            status: None,
            commands: Some(commands),
            mailbox: Arc::default(),
            stderr: Arc::default(),
            transcript: VecDeque::new(),
            cancel,
            quit_timeout,
        };
        let mailbox = Arc::clone(&process.mailbox);
        let stderr = Arc::clone(&process.stderr);
        spawn_thread("engine-stdout", move || {
            if let Some(stdout) = stdout {
                read_lines(BufReader::new(stdout), |line| mailbox.push(line));
            }
            mailbox.close();
        })?;
        spawn_thread("engine-stderr", move || {
            if let Some(pipe) = stderr_pipe {
                read_tail(pipe, &stderr);
            }
        })?;
        spawn_thread("engine-stdin", move || {
            if let Some(stdin) = stdin {
                write_lines(stdin, &queue);
            }
        })?;
        Ok(process)
    }

    /// Queues a command. If the process is gone, waiting for the answer will
    /// tell.
    pub(super) fn send(&mut self, line: &str) {
        self.note('>', line);
        if let Some(commands) = &self.commands {
            let _ = commands.send(format!("{line}\n"));
        }
    }

    /// Waits for the next line.
    pub(super) fn receive(&mut self, deadline: Instant) -> Result<String, ReceiveError> {
        let line = self.mailbox.receive(deadline, &self.cancel)?;
        self.note('<', &line);
        Ok(line)
    }

    /// Forgets unread lines, which cannot be answers to a later command.
    pub(super) fn discard_output(&mut self) {
        lock(&self.mailbox.queue).lines.clear();
    }

    fn note(&mut self, direction: char, line: &str) {
        if self.transcript.len() >= MAX_TRANSCRIPT_LINES {
            self.transcript.pop_front();
        }
        let line: String = line.chars().take(MAX_TRANSCRIPT_LINE_CHARS).collect();
        self.transcript.push_back(format!("{direction} {line}"));
    }

    /// Returns the end of the conversation and of standard error.
    pub(super) fn diagnostics(&self) -> String {
        let stderr: Vec<u8> = lock(&self.stderr).iter().copied().collect();
        let mut text = String::from("--- last messages ---\n");
        for line in &self.transcript {
            text += line;
            text.push('\n');
        }
        text += "--- end of standard error ---\n";
        text += &String::from_utf8_lossy(&stderr);
        text
    }

    /// Waits for the process to end by itself and returns how it did.
    pub(super) fn wait(&mut self, timeout: Duration) -> Option<ExitStatus> {
        let deadline = Instant::now() + timeout;
        loop {
            if self.status.is_none() && self.has_ended() {
                self.kill();
            }
            if self.status.is_some() || Instant::now() >= deadline {
                return self.status;
            }
            thread::sleep(Duration::from_millis(2));
        }
    }

    /// Returns whether the process has ended, without collecting it. Until then
    /// its identifier and that of its group cannot be given to another process,
    /// so whatever it left behind can be killed safely.
    fn has_ended(&self) -> bool {
        let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
        let status = waitid(WaitId::Pid(Pid::from_child(&self.child)), options);
        matches!(status, Ok(Some(_)))
    }

    /// Ends the process and everything it started, immediately. If the process
    /// has already ended, this collects its exit status.
    pub(super) fn kill(&mut self) {
        self.commands = None;
        if self.status.is_some() {
            return;
        }
        // The child was not waited for, so its identifier is still its own.
        if kill_process_group(Pid::from_child(&self.child), Signal::KILL).is_err() {
            let _ = self.child.kill();
        }
        self.status = self.child.wait().ok();
    }

    #[cfg(test)]
    pub(super) fn id(&self) -> u32 {
        self.child.id()
    }
}

/// Asks the process to quit, and kills it if it does not.
impl Drop for EngineProcess {
    fn drop(&mut self) {
        if self.status.is_none() && self.commands.is_some() {
            self.send("quit");
            // Closes the engine's input once the command is written.
            self.commands = None;
            self.wait(self.quit_timeout);
        }
        self.kill();
    }
}

fn spawn_thread(name: &str, body: impl FnOnce() + Send + 'static) -> io::Result<()> {
    // The threads end when the pipes close, at the latest when the process is
    // killed. They are not joined, since a stray grandchild could keep a pipe
    // open.
    thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1 << 18)
        .spawn(body)
        .map(drop)
}

/// Calls `handle` for each line until the end of the input. Invalid UTF-8 is
/// replaced, and the excess of overlong lines is discarded.
fn read_lines(mut input: impl BufRead, mut handle: impl FnMut(String)) {
    let mut line = Vec::new();
    loop {
        let buffer = match input.fill_buf() {
            Ok(buffer) => buffer,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return,
        };
        if buffer.is_empty() {
            if !line.is_empty() {
                handle(String::from_utf8_lossy(&line).trim_end().to_owned());
            }
            return;
        }
        let end = buffer.iter().position(|&byte| byte == b'\n');
        let part = &buffer[..end.unwrap_or(buffer.len())];
        let room = MAX_LINE_BYTES - line.len();
        line.extend_from_slice(&part[..part.len().min(room)]);
        let used = end.map_or(buffer.len(), |end| end + 1);
        input.consume(used);
        if end.is_some() {
            handle(String::from_utf8_lossy(&line).trim_end().to_owned());
            line.clear();
        }
    }
}

fn read_tail(mut input: impl Read, tail: &Mutex<VecDeque<u8>>) {
    let mut buffer = [0; 4096];
    loop {
        match input.read(&mut buffer) {
            Ok(0) => return,
            Ok(count) => {
                let mut tail = lock(tail);
                tail.extend(&buffer[..count]);
                let excess = tail.len().saturating_sub(MAX_STDERR_BYTES);
                tail.drain(..excess);
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return,
        }
    }
}

fn write_lines(mut output: impl Write, lines: &Receiver<String>) {
    for line in lines {
        if output
            .write_all(line.as_bytes())
            .and_then(|()| output.flush())
            .is_err()
        {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_split_and_bounded() {
        let mut input = b"one\r\n\ntwo \xff\n".to_vec();
        input.extend(vec![b'x'; 3 * MAX_LINE_BYTES]);
        input.extend(b"\nlast");
        let mut lines = Vec::new();
        read_lines(BufReader::with_capacity(100, &input[..]), |line| {
            lines.push(line)
        });
        assert_eq!(lines[..3], ["one", "", "two \u{fffd}"]);
        assert_eq!(lines[3].len(), MAX_LINE_BYTES);
        assert_eq!(lines[4], "last");
    }

    #[test]
    fn floods_do_not_displace_answers() {
        let mailbox = Mailbox::default();
        mailbox.push("readyok".to_owned());
        for i in 0..10 * MAX_QUEUED_LINES {
            mailbox.push(format!("info nodes {i}"));
        }
        assert_eq!(lock(&mailbox.queue).lines.len(), MAX_QUEUED_LINES);
        let soon = Instant::now() + Duration::from_secs(5);
        assert_eq!(
            mailbox.receive(soon, &SearchControl::new()),
            Ok("readyok".to_owned())
        );
    }

    #[test]
    fn a_flood_does_not_postpone_the_deadline() {
        let mailbox = Mailbox::default();
        mailbox.push("info".to_owned());
        assert_eq!(
            mailbox.receive(Instant::now(), &SearchControl::new()),
            Err(ReceiveError::Timeout)
        );
    }

    #[test]
    fn only_the_end_of_standard_error_is_kept() {
        let tail = Mutex::default();
        let mut input = vec![b'a'; 5 * MAX_STDERR_BYTES];
        input.extend(b"the reason");
        read_tail(&input[..], &tail);
        let tail: Vec<u8> = lock(&tail).iter().copied().collect();
        assert_eq!(tail.len(), MAX_STDERR_BYTES);
        assert!(tail.ends_with(b"the reason"));
    }

    fn shell(script: &str) -> EngineProcess {
        let cancel = SearchControl::new();
        let timeout = Duration::from_millis(200);
        EngineProcess::spawn(Path::new("/bin/sh"), &["-c", script], None, cancel, timeout).unwrap()
    }

    fn is_alive(pid: u32) -> bool {
        let output = Command::new("ps")
            .args(["-o", "stat=", "-p", &pid.to_string()])
            .output();
        // A zombie of another parent only waits to be collected.
        output.is_ok_and(|output| {
            let state = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            !state.is_empty() && !state.starts_with('Z')
        })
    }

    #[test]
    fn stubborn_processes_are_killed_with_their_children() {
        // The shell ignores the end of its input, and so does its child.
        let mut process = shell("sleep 1000 & echo $!; trap '' TERM; while :; do sleep 1; done");
        let child = process
            .receive(Instant::now() + Duration::from_secs(10))
            .unwrap();
        let child: u32 = child.parse().unwrap();
        let id = process.id();
        assert!(is_alive(id) && is_alive(child));
        drop(process);
        let deadline = Instant::now() + Duration::from_secs(10);
        while is_alive(id) || is_alive(child) {
            assert!(Instant::now() < deadline, "processes are left over");
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn children_of_a_process_that_ended_by_itself_are_killed() {
        // Like a wrapper script that crashes while its engine keeps running.
        let mut process = shell("sleep 1000 & echo $!; exit 3");
        let child = process
            .receive(Instant::now() + Duration::from_secs(10))
            .unwrap();
        let child: u32 = child.parse().unwrap();
        let status = process.wait(Duration::from_secs(10)).unwrap();
        assert_eq!(status.code(), Some(3));
        drop(process);
        let deadline = Instant::now() + Duration::from_secs(5);
        while is_alive(child) {
            if Instant::now() >= deadline {
                let _ = Command::new("kill").arg(child.to_string()).status();
                panic!("the child is left over");
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn a_process_that_does_not_read_cannot_block_the_arena() {
        let mut process = shell("sleep 1000");
        let long = "x".repeat(1 << 20);
        let start = Instant::now();
        process.send(&long);
        assert!(start.elapsed() < Duration::from_secs(1));
    }
}
