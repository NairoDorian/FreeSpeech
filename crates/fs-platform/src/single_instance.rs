//! One running instance per user, and the way later launches reach it.
//!
//! The first process holds a lock (Windows: a named mutex; elsewhere: a locked file) and listens on
//! a local endpoint (a named pipe; a Unix socket). A later launch sends what its command line asks
//! for, waits for the acknowledgement and exits.
//!
//! On Windows both names are visible to the whole computer, so they contain the user's security
//! identifier (SID): users who are signed in at once each get an instance of their own, and one
//! user gets a single instance across sessions, which share the settings and the database. Only
//! that user may open the two objects, and a launch sends nothing to a pipe of anyone else.

use std::ffi::{OsStr, OsString};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, ensure};
use fs_core::identity::IDENTIFIER;
use serde::{Deserialize, Serialize};

/// How long a launch keeps trying to reach the running instance. It also covers the time a
/// quitting instance needs to release the lock, e.g. when the updater restarts the application.
const REACH_TIMEOUT: Duration = Duration::from_secs(3);
const REACH_RETRY: Duration = Duration::from_millis(50);

/// How long the running instance may take to acknowledge.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(3);

/// How long a launch may take to send its message, and then to read the answer. A connection that
/// stays silent would otherwise occupy a thread for good.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Pause after a failed accept, so that a lasting error does not occupy a core.
const ACCEPT_RETRY: Duration = Duration::from_millis(200);

const MAX_MESSAGE: usize = 64 * 1024;
const ACKNOWLEDGED: u8 = 1;

/// Something a launch asks the running instance to do.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaunchCommand {
    /// Start or stop a recording.
    Toggle,
    /// The same, with post-processing.
    TogglePostProcess,
    Cancel,
    OpenSettings,
    /// An absolute path.
    TranscribeFile(PathBuf),
}

impl LaunchCommand {
    /// Reads the commands off a command line, program name excluded. Both the spelling of this
    /// release and that of earlier ones are understood, because users have them in scripts and
    /// compositor settings. Other arguments are ignored. A relative path is resolved against
    /// `cwd`, since the running instance has another working directory.
    pub fn parse(args: impl IntoIterator<Item = OsString>, cwd: &Path) -> Vec<Self> {
        let file = |path: &OsStr| Self::TranscribeFile(cwd.join(path));
        let mut commands = Vec::new();
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            match arg.to_str() {
                Some("--toggle" | "--toggle-transcription") => commands.push(Self::Toggle),
                Some("--toggle-post-process") => commands.push(Self::TogglePostProcess),
                Some("--cancel") => commands.push(Self::Cancel),
                Some("--open-settings") => commands.push(Self::OpenSettings),
                Some("--transcribe-file" | "-f") => {
                    commands.extend(args.next().map(|path| file(&path)));
                }
                Some(other) => {
                    let path = other.strip_prefix("--transcribe-file=");
                    commands.extend(path.map(|path| file(OsStr::new(path))));
                }
                None => {}
            }
        }
        commands
    }

    /// The commands of this process's own command line.
    pub fn from_env() -> Vec<Self> {
        let cwd = std::env::current_dir().unwrap_or_default();
        Self::parse(std::env::args_os().skip(1), &cwd)
    }
}

/// What this process is.
pub enum Launch {
    /// The only instance. Keep the value for as long as the application runs.
    Primary(PrimaryInstance),
    /// A later launch whose commands the running instance has taken. Exit now.
    Forwarded,
}

/// Becomes the primary instance, or hands `commands` to the one that runs. A launch without
/// commands asks it to open its settings, as clicking the application's icon again should.
///
/// `commands` are not delivered to this process when it turns out to be the primary: the caller
/// has them. Fails when another instance holds the lock but does not answer; the caller should
/// exit then too. May block for a few seconds.
pub fn acquire_or_forward(commands: &[LaunchCommand]) -> Result<Launch> {
    acquire(&format!("{IDENTIFIER}.instance"), commands)
}

fn acquire(name: &str, commands: &[LaunchCommand]) -> Result<Launch> {
    const UNREACHABLE: &str = "another instance is running but cannot be reached";

    let open_settings = [LaunchCommand::OpenSettings];
    let commands = if commands.is_empty() {
        &open_settings[..]
    } else {
        commands
    };
    let deadline = Instant::now() + REACH_TIMEOUT;
    loop {
        if let Some(lock) = os::lock(name)? {
            return Ok(Launch::Primary(PrimaryInstance::start(name, lock)));
        }
        let failure = match os::connect(name) {
            Ok(stream) => match forward(stream, commands)? {
                Ok(()) => return Ok(Launch::Forwarded),
                // It was quitting. Either it releases the lock, or its successor listens soon.
                Err(err) if is_disconnect(&err) => err,
                Err(err) => {
                    return Err(err).context("the running instance did not take the request");
                }
            },
            Err(err) if err.kind() == io::ErrorKind::PermissionDenied => {
                return Err(err).context(UNREACHABLE);
            }
            // Not listening yet, busy with another launch, or quitting.
            Err(err) => err,
        };
        if Instant::now() >= deadline {
            return Err(failure).context(UNREACHABLE);
        }
        thread::sleep(REACH_RETRY);
    }
}

/// Whether the other side closed the connection before the exchange was complete.
fn is_disconnect(err: &io::Error) -> bool {
    /// `ERROR_PIPE_NOT_CONNECTED`, which has no `ErrorKind` of its own.
    const PIPE_NOT_CONNECTED: i32 = 233;

    matches!(
        err.kind(),
        io::ErrorKind::BrokenPipe
            | io::ErrorKind::UnexpectedEof
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::NotConnected
    ) || (cfg!(windows) && err.raw_os_error() == Some(PIPE_NOT_CONNECTED))
}

/// The inner result is that of the exchange with the running instance. The outer one fails when
/// there is no point in trying again.
fn forward(stream: os::Stream, commands: &[LaunchCommand]) -> Result<io::Result<()>> {
    let mut message = serde_json::to_vec(commands).context("encode the launch commands")?;
    message.push(b'\n');
    ensure!(message.len() <= MAX_MESSAGE, "the command line is too long");

    // On a thread of its own, because a read from a pipe has no timeout.
    let (done, answer) = mpsc::channel();
    thread::Builder::new()
        .name("instance-forward".to_owned())
        .spawn(move || {
            let _ = done.send(exchange(stream, &message));
        })?;
    answer
        .recv_timeout(ANSWER_TIMEOUT)
        .context("the running instance did not answer")
}

fn exchange(mut stream: os::Stream, message: &[u8]) -> io::Result<()> {
    stream.write_all(message)?;
    let mut answer = [0];
    stream.read_exact(&mut answer)?;
    if answer[0] == ACKNOWLEDGED {
        Ok(())
    } else {
        Err(io::ErrorKind::InvalidData.into())
    }
}

/// Holds the instance lock and receives the commands of later launches.
pub struct PrimaryInstance {
    commands: async_channel::Receiver<LaunchCommand>,
    stop: Arc<AtomicBool>,
    name: String,
    listener: Option<JoinHandle<()>>,
    /// Released last, after the endpoint is gone.
    _lock: os::Lock,
}

impl PrimaryInstance {
    /// Without an endpoint the application still works, so that failure is only logged.
    fn start(name: &str, lock: os::Lock) -> Self {
        let (sender, commands) = async_channel::unbounded();
        let stop = Arc::new(AtomicBool::new(false));
        let listener = os::Listener::bind(name).and_then(|listener| {
            let stop = Arc::clone(&stop);
            thread::Builder::new()
                .name("instance-listener".to_owned())
                .spawn(move || listen(listener, &sender, &stop))
        });
        if let Err(err) = &listener {
            log::warn!("Later launches cannot reach this instance: {err}");
        }
        Self {
            commands,
            stop,
            name: name.to_owned(),
            listener: listener.ok(),
            _lock: lock,
        }
    }

    /// The commands later launches forward, in order. The channel closes when `self` is dropped,
    /// or at once if this instance cannot be reached.
    pub fn commands(&self) -> async_channel::Receiver<LaunchCommand> {
        self.commands.clone()
    }
}

impl Drop for PrimaryInstance {
    fn drop(&mut self) {
        let Some(listener) = self.listener.take() else {
            return;
        };
        self.stop.store(true, Ordering::Release);
        // The thread waits for a connection, so it gets one. If that fails, the thread may never
        // notice; it is left to the end of the process then.
        let woken = os::connect(&self.name).is_ok();
        if woken || listener.is_finished() {
            let _ = listener.join();
        }
    }
}

fn listen(
    mut listener: os::Listener,
    commands: &async_channel::Sender<LaunchCommand>,
    stop: &AtomicBool,
) {
    loop {
        let stream = listener.accept();
        if stop.load(Ordering::Acquire) {
            return;
        }
        let served = stream.and_then(|stream| {
            let commands = commands.clone();
            // A launch that never finishes its message must not keep others out.
            thread::Builder::new()
                .name("instance-request".to_owned())
                .spawn(move || {
                    if let Err(err) = serve(stream, &commands) {
                        log::warn!("A later launch could not be served: {err:#}");
                    }
                })
        });
        if let Err(err) = served {
            log::warn!("A later launch was not accepted: {err}");
            thread::sleep(ACCEPT_RETRY);
        }
    }
}

fn serve(mut stream: os::Stream, commands: &async_channel::Sender<LaunchCommand>) -> Result<()> {
    let message = read_message(&mut stream, Instant::now() + REQUEST_TIMEOUT)?;
    let received: Vec<LaunchCommand> = serde_json::from_slice(&message)?;
    for command in received {
        commands.try_send(command)?;
    }
    stream.write_all(&[ACKNOWLEDGED])?;
    os::finish(&stream, Instant::now() + REQUEST_TIMEOUT);
    Ok(())
}

/// Reads up to the line break that ends a message. The deadline is for the whole message, so a
/// sender cannot extend it byte by byte.
fn read_message(stream: &mut os::Stream, deadline: Instant) -> Result<Vec<u8>> {
    let mut message = Vec::new();
    let mut chunk = [0; 4096];
    loop {
        os::wait_readable(stream, deadline)?;
        let count = stream.read(&mut chunk)?;
        let received = &chunk[..count];
        ensure!(!received.is_empty(), "the message is incomplete");
        let end = received.iter().position(|byte| *byte == b'\n');
        message.extend_from_slice(&received[..end.unwrap_or(count)]);
        ensure!(message.len() <= MAX_MESSAGE, "the message is too long");
        if end.is_some() {
            return Ok(message);
        }
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::thread;
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::{
        E_ACCESSDENIED, ERROR_ALREADY_EXISTS, ERROR_PIPE_CONNECTED, GetLastError, HANDLE, HLOCAL,
        LocalFree,
    };
    use windows::Win32::Security::Authorization::{
        ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW,
        SDDL_REVISION_1,
    };
    use windows::Win32::Security::{
        GetTokenInformation, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_QUERY, TOKEN_USER,
        TokenUser,
    };
    use windows::Win32::Storage::FileSystem::{
        FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAGS_AND_ATTRIBUTES, PIPE_ACCESS_DUPLEX,
        SECURITY_IDENTIFICATION,
    };
    use windows::Win32::System::Pipes::{
        ConnectNamedPipe, CreateNamedPipeW, GetNamedPipeServerProcessId, PIPE_READMODE_BYTE,
        PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
        PeekNamedPipe,
    };
    use windows::Win32::System::Threading::{
        CreateMutexW, GetCurrentProcess, OpenProcess, OpenProcessToken,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::WindowsAndMessaging::AllowSetForegroundWindow;
    use windows::core::{HSTRING, PWSTR};

    const BUFFER: u32 = 4096;

    /// A blocking pipe has no read timeout, so it is asked at this interval while a launch is being
    /// served. That normally takes one or two rounds, and never more than the deadline.
    const PEEK_INTERVAL: Duration = Duration::from_millis(5);

    pub(super) type Stream = File;

    /// Gives back the Win32 code inside an `HRESULT`, by which `io::Error` finds its kind.
    fn io_error(err: windows::core::Error) -> io::Error {
        let code = err.code().0 as u32;
        if code >> 16 == 0x8007 {
            io::Error::from_raw_os_error((code & 0xFFFF) as i32)
        } else {
            err.into()
        }
    }

    /// The user a process runs as, in the form `S-1-5-21-…`.
    fn user_sid(process: HANDLE) -> windows::core::Result<String> {
        let mut token = HANDLE::default();
        // SAFETY: `token` outlives the call; an unusable process handle makes it fail.
        unsafe { OpenProcessToken(process, TOKEN_QUERY, &raw mut token) }?;
        // SAFETY: the token was just opened and has no other owner.
        let token = unsafe { OwnedHandle::from_raw_handle(token.0) };

        // A TOKEN_USER is followed by the SID it points to, 68 bytes at most; `u64` aligns both.
        let mut buffer = [0u64; 16];
        let mut written = 0;
        // SAFETY: the token is open, and the buffer is writable for the size given.
        unsafe {
            GetTokenInformation(
                HANDLE(token.as_raw_handle()),
                TokenUser,
                Some(buffer.as_mut_ptr().cast::<c_void>()),
                size_of_val(&buffer) as u32,
                &raw mut written,
            )
        }?;
        // SAFETY: the call succeeded, so the aligned buffer starts with a TOKEN_USER.
        let user = unsafe { buffer.as_ptr().cast::<TOKEN_USER>().read() };
        let mut text = PWSTR::null();
        // SAFETY: the SID is valid and lies in `buffer`, which is alive; `text` outlives the call.
        unsafe { ConvertSidToStringSidW(user.User.Sid, &raw mut text) }?;
        // SAFETY: the call succeeded, so `text` is a null-terminated string.
        let sid = String::from_utf16_lossy(unsafe { text.as_wide() });
        // SAFETY: the string was allocated by the call above for its caller to free, and is not
        // used again.
        let _ = unsafe { LocalFree(Some(HLOCAL(text.0.cast::<c_void>()))) };
        Ok(sid)
    }

    pub(super) fn own_sid() -> windows::core::Result<String> {
        // SAFETY: returns a constant that stands for this process and needs no closing.
        user_sid(unsafe { GetCurrentProcess() })
    }

    /// Security for an object that one user may open, and nobody else.
    struct UserOnly(PSECURITY_DESCRIPTOR);

    impl UserOnly {
        fn new(sid: &str) -> windows::core::Result<Self> {
            // A protected list with one entry: generic access, all of it, for this user.
            let text = HSTRING::from(format!("D:P(A;;GA;;;{sid})"));
            let mut descriptor = PSECURITY_DESCRIPTOR::default();
            // SAFETY: `text` is a null-terminated string that outlives the call, as `descriptor`
            // does; the size is not asked for.
            unsafe {
                ConvertStringSecurityDescriptorToSecurityDescriptorW(
                    &text,
                    SDDL_REVISION_1,
                    &raw mut descriptor,
                    None,
                )
            }?;
            Ok(Self(descriptor))
        }

        /// Valid for as long as `self` is.
        fn attributes(&self) -> SECURITY_ATTRIBUTES {
            SECURITY_ATTRIBUTES {
                nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
                lpSecurityDescriptor: self.0.0,
                bInheritHandle: false.into(),
            }
        }
    }

    impl Drop for UserOnly {
        fn drop(&mut self) {
            // SAFETY: the descriptor was allocated for `self` to free and has no other owner.
            let _ = unsafe { LocalFree(Some(HLOCAL(self.0.0))) };
        }
    }

    /// The mutex exists for as long as a handle to it is open; nobody ever waits on it.
    pub(super) struct Lock {
        _mutex: OwnedHandle,
    }

    pub(super) fn lock(name: &str) -> windows::core::Result<Option<Lock>> {
        let sid = own_sid()?;
        let security = UserOnly::new(&sid)?;
        let attributes = security.attributes();
        // Global: a user signed in twice has one set of settings, so there is one instance.
        let name = HSTRING::from(format!(r"Global\{name}.{sid}"));
        // SAFETY: `name` is a null-terminated string that outlives the call, as do `attributes` and
        // the descriptor they point to, which `security` owns.
        let created = unsafe { CreateMutexW(Some(&raw const attributes), false, &name) };
        // SAFETY: reads a thread-local value. Nothing since the call above could have changed it.
        let last_error = unsafe { GetLastError() };
        let mutex = match created {
            // SAFETY: the handle was just opened and has no other owner.
            Ok(handle) => unsafe { OwnedHandle::from_raw_handle(handle.0) },
            // It exists, and whoever made it does not let this process in.
            Err(err) if err.code() == E_ACCESSDENIED => return Ok(None),
            Err(err) => return Err(err),
        };
        Ok((last_error != ERROR_ALREADY_EXISTS).then_some(Lock { _mutex: mutex }))
    }

    fn pipe_path(name: &str, sid: &str) -> String {
        format!(r"\\.\pipe\{name}.{sid}")
    }

    fn create_pipe(
        path: &HSTRING,
        sid: &str,
        flags: FILE_FLAGS_AND_ATTRIBUTES,
    ) -> io::Result<File> {
        let security = UserOnly::new(sid).map_err(io_error)?;
        let attributes = security.attributes();
        // SAFETY: `path` is a null-terminated string that outlives the call, as do `attributes` and
        // the descriptor they point to, which `security` owns.
        let pipe = unsafe {
            CreateNamedPipeW(
                path,
                PIPE_ACCESS_DUPLEX | flags,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                PIPE_UNLIMITED_INSTANCES,
                BUFFER,
                BUFFER,
                0,
                Some(&raw const attributes),
            )
        };
        if pipe.is_invalid() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the handle was just opened and has no other owner.
        Ok(unsafe { File::from_raw_handle(pipe.0) })
    }

    pub(super) struct Listener {
        path: HSTRING,
        sid: String,
        /// The pipe instance the next client gets.
        next: Option<File>,
    }

    impl Listener {
        pub(super) fn bind(name: &str) -> io::Result<Self> {
            let sid = own_sid().map_err(io_error)?;
            let path = HSTRING::from(pipe_path(name, &sid));
            // Fails if another process has taken the name.
            let first = create_pipe(&path, &sid, FILE_FLAG_FIRST_PIPE_INSTANCE)?;
            Ok(Self {
                path,
                sid,
                next: Some(first),
            })
        }

        pub(super) fn accept(&mut self) -> io::Result<File> {
            let pipe = match self.next.take() {
                Some(pipe) => pipe,
                None => create_pipe(&self.path, &self.sid, FILE_FLAGS_AND_ATTRIBUTES(0))?,
            };
            // SAFETY: the handle is an open pipe in blocking mode, which needs no OVERLAPPED.
            let connected = unsafe { ConnectNamedPipe(HANDLE(pipe.as_raw_handle()), None) };
            // Before this one is given away, so that the name never disappears.
            self.next = create_pipe(&self.path, &self.sid, FILE_FLAGS_AND_ATTRIBUTES(0)).ok();
            match connected {
                // A client that was faster than the call is reported as an error.
                Err(err) if err.code() != ERROR_PIPE_CONNECTED.to_hresult() => Err(io_error(err)),
                _ => Ok(pipe),
            }
        }
    }

    /// Connects to the running instance, if it is one of this user. The name of the pipe does not
    /// prove that: whoever creates it first has it.
    pub(super) fn connect(name: &str) -> io::Result<File> {
        let sid = own_sid().map_err(io_error)?;
        let pipe = OpenOptions::new()
            .read(true)
            .write(true)
            // A foreign process that took the name may learn who this is, not act as this user.
            .security_qos_flags(SECURITY_IDENTIFICATION.0)
            .open(pipe_path(name, &sid))?;
        let mut server = 0;
        // SAFETY: the handle is an open pipe, and `server` outlives the call.
        unsafe { GetNamedPipeServerProcessId(HANDLE(pipe.as_raw_handle()), &raw mut server) }
            .map_err(io_error)?;
        if process_sid(server).map_err(io_error)? != sid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the pipe belongs to a process of another user",
            ));
        }
        // Windows lets a background process show its window in front only if the one the user
        // started allows it. Best effort: the window opens either way.
        // SAFETY: passes a process id by value.
        let _ = unsafe { AllowSetForegroundWindow(server) };
        Ok(pipe)
    }

    fn process_sid(process: u32) -> windows::core::Result<String> {
        // SAFETY: no pointer is passed; the result is checked.
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, process) }?;
        // SAFETY: the handle was just opened and has no other owner.
        let handle = unsafe { OwnedHandle::from_raw_handle(handle.0) };
        user_sid(HANDLE(handle.as_raw_handle()))
    }

    /// The number of bytes that can be read at once. Fails when the other side is gone.
    fn available(stream: &File) -> io::Result<u32> {
        let mut available = 0;
        // SAFETY: the handle is an open pipe, and `available` outlives the call; nothing is read.
        unsafe {
            PeekNamedPipe(
                HANDLE(stream.as_raw_handle()),
                None,
                0,
                None,
                Some(&raw mut available),
                None,
            )
        }
        .map_err(io_error)?;
        Ok(available)
    }

    /// Returns when a read would not block.
    pub(super) fn wait_readable(stream: &File, deadline: Instant) -> io::Result<()> {
        while available(stream)? == 0 {
            if Instant::now() >= deadline {
                return Err(io::ErrorKind::TimedOut.into());
            }
            thread::sleep(PEEK_INTERVAL);
        }
        Ok(())
    }

    /// Closing a pipe discards what was not read, so this waits until the client, having read the
    /// answer, closes its end. Flushing would wait for that too, but without a deadline.
    pub(super) fn finish(stream: &File, deadline: Instant) {
        while available(stream).is_ok() && Instant::now() < deadline {
            thread::sleep(PEEK_INTERVAL);
        }
    }
}

#[cfg(unix)]
mod os {
    use std::fs::{self, File, OpenOptions, Permissions, TryLockError};
    use std::io;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::PathBuf;
    use std::time::Instant;

    pub(super) type Stream = UnixStream;

    /// The kernel releases it when the process ends, however that happens.
    pub(super) struct Lock {
        _file: File,
    }

    /// Directly in the runtime or cache folder: a socket path may not exceed about 100 bytes.
    fn path(name: &str, extension: &str) -> io::Result<PathBuf> {
        let folder = dirs::runtime_dir()
            .or_else(dirs::cache_dir)
            .ok_or_else(|| io::Error::other("this user has no runtime or cache directory"))?;
        fs::create_dir_all(&folder)?;
        Ok(folder.join(format!("{name}.{extension}")))
    }

    pub(super) fn lock(name: &str) -> io::Result<Option<Lock>> {
        // The file stays behind on purpose: removing it would let two processes lock two files.
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o600)
            .open(path(name, "lock")?)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Lock { _file: file })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(err)) => Err(err),
        }
    }

    pub(super) struct Listener {
        socket: UnixListener,
        path: PathBuf,
    }

    impl Listener {
        /// Called with the lock held, so a socket that exists is left from a crash.
        pub(super) fn bind(name: &str) -> io::Result<Self> {
            let path = path(name, "sock")?;
            match fs::remove_file(&path) {
                Err(err) if err.kind() != io::ErrorKind::NotFound => return Err(err),
                _ => {}
            }
            let socket = UnixListener::bind(&path)?;
            fs::set_permissions(&path, Permissions::from_mode(0o600))?;
            Ok(Self { socket, path })
        }

        pub(super) fn accept(&mut self) -> io::Result<UnixStream> {
            let (stream, _) = self.socket.accept()?;
            Ok(stream)
        }
    }

    impl Drop for Listener {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    pub(super) fn connect(name: &str) -> io::Result<UnixStream> {
        UnixStream::connect(path(name, "sock")?)
    }

    /// Gives the next read the time that is left.
    pub(super) fn wait_readable(stream: &UnixStream, deadline: Instant) -> io::Result<()> {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        stream.set_read_timeout(Some(left))
    }

    /// A socket delivers what was written after it is closed.
    pub(super) fn finish(_stream: &UnixStream, _deadline: Instant) {}
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;

    use super::*;

    /// A name no other test, test run or installed application uses.
    fn unique_name() -> String {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        format!("fs-test-{}-{number}", std::process::id())
    }

    fn primary(name: &str) -> PrimaryInstance {
        match acquire(name, &[]).expect("acquire") {
            Launch::Primary(instance) => instance,
            Launch::Forwarded => panic!("another instance holds {name}"),
        }
    }

    fn parse(args: &[&str]) -> Vec<LaunchCommand> {
        LaunchCommand::parse(args.iter().map(OsString::from), Path::new("folder"))
    }

    #[test]
    fn later_launches_reach_the_first_one() {
        let name = unique_name();
        let instance = primary(&name);
        let received = instance.commands();
        let file = LaunchCommand::TranscribeFile(PathBuf::from("Große Datei.wav"));

        let sent = [LaunchCommand::Toggle, file.clone()];
        assert!(matches!(
            acquire(&name, &sent).expect("forward"),
            Launch::Forwarded
        ));
        assert!(matches!(
            acquire(&name, &[]).expect("forward"),
            Launch::Forwarded
        ));

        // Acknowledged means delivered, so nothing has to be waited for.
        assert_eq!(received.try_recv(), Ok(LaunchCommand::Toggle));
        assert_eq!(received.try_recv(), Ok(file));
        assert_eq!(received.try_recv(), Ok(LaunchCommand::OpenSettings));
        assert!(received.is_empty());
    }

    #[test]
    fn the_name_is_free_after_the_instance_ends() {
        let name = unique_name();
        let first = primary(&name);
        let received = first.commands();
        drop(first);
        assert!(received.is_closed());
        drop(primary(&name));
    }

    #[test]
    fn a_broken_message_is_refused_and_does_no_harm() {
        let name = unique_name();
        let instance = primary(&name);
        let stream = os::connect(&name).expect("connect");
        assert!(exchange(stream, b"not json\n").is_err());

        // The endpoint may need a moment to offer the next connection.
        let launch = acquire(&name, &[LaunchCommand::Cancel]).expect("forward");
        assert!(matches!(launch, Launch::Forwarded));
        assert_eq!(instance.commands().try_recv(), Ok(LaunchCommand::Cancel));
    }

    #[test]
    fn a_silent_connection_is_given_up() {
        let name = unique_name();
        let mut listener = os::Listener::bind(&name).expect("bind");
        let mut client = os::connect(&name).expect("connect");
        let mut server = listener.accept().expect("accept");
        let soon = || Instant::now() + Duration::from_millis(50);
        assert!(read_message(&mut server, soon()).is_err());

        // Nor does a message without an end keep it.
        client.write_all(b"[").expect("write");
        assert!(read_message(&mut server, soon()).is_err());

        client.write_all(b"[]\n").expect("write");
        let message = read_message(&mut server, Instant::now() + REQUEST_TIMEOUT);
        assert_eq!(message.expect("a message"), b"[]");
    }

    #[test]
    fn a_launch_during_a_quit_becomes_the_next_instance() {
        let name = unique_name();
        let lock = os::lock(&name).expect("lock").expect("the name is free");
        let mut listener = os::Listener::bind(&name).expect("bind");
        let quitting = thread::spawn(move || {
            // Accepts the launch, but ends without an answer.
            drop(listener.accept());
            drop(listener);
            drop(lock);
        });
        let launch = acquire(&name, &[LaunchCommand::Toggle]).expect("acquire");
        assert!(matches!(launch, Launch::Primary(_)));
        quitting.join().expect("the quitting instance");
    }

    #[cfg(windows)]
    #[test]
    fn the_user_is_known() {
        assert!(os::own_sid().expect("a SID").starts_with("S-1-"));
    }

    #[test]
    fn old_and_new_flags_are_understood() {
        assert_eq!(
            parse(&["--toggle", "--toggle-transcription"]),
            [LaunchCommand::Toggle, LaunchCommand::Toggle]
        );
        assert_eq!(
            parse(&["--debug", "--toggle-post-process", "--cancel"]),
            [LaunchCommand::TogglePostProcess, LaunchCommand::Cancel]
        );
        assert_eq!(parse(&["--open-settings"]), [LaunchCommand::OpenSettings]);
        assert!(parse(&["--start-hidden", "file.wav"]).is_empty());
    }

    #[test]
    fn file_paths_become_independent_of_the_working_directory() {
        let expected = [LaunchCommand::TranscribeFile(
            Path::new("folder").join("a b.wav"),
        )];
        assert_eq!(parse(&["--transcribe-file", "a b.wav"]), expected);
        assert_eq!(parse(&["--transcribe-file=a b.wav"]), expected);
        assert_eq!(parse(&["-f", "a b.wav"]), expected);
        assert!(parse(&["--transcribe-file"]).is_empty());

        let absolute = std::env::temp_dir().join("a.wav");
        assert_eq!(
            parse(&["-f", absolute.to_str().expect("a Unicode path")]),
            [LaunchCommand::TranscribeFile(absolute)]
        );
    }
}
