//! Checking GitHub for a newer TorCDF, and updating to it.
//!
//! Once a day at most (Settings can turn it off), and whenever asked from
//! Help → Check for updates, the latest release is read from GitHub's API:
//! one HTTPS request that says nothing about the user's files. Updating
//! downloads that release's installer and `SHA256SUMS.txt`, checks the
//! installer against its checksum and runs it silently, for the current
//! user or for all users as TorCDF was installed; TorCDF then closes so the
//! installer can replace it, and the installer starts the new version.
//! A `torcdf.exe` run without installing gets the download page instead.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use eframe::egui;
use serde::Deserialize;

use crate::app::Job;

/// The running version.
pub const CURRENT: &str = env!("CARGO_PKG_VERSION");
/// GitHub's answer for the newest release (drafts and pre-releases never).
const LATEST_URL: &str = "https://api.github.com/repos/Baran-Oz/TorCDF/releases/latest";
/// Where release files are served from; other download addresses are refused.
const DOWNLOAD_PREFIX: &str = "https://github.com/Baran-Oz/TorCDF/releases/download/";
/// The releases page, when GitHub's answer names no page of its own.
pub const RELEASES_PAGE: &str = "https://github.com/Baran-Oz/TorCDF/releases/latest";
/// Least time between automatic checks.
const CHECK_EVERY_SECS: u64 = 24 * 60 * 60;
/// Folders in `%TEMP%` that hold downloaded installers start with this.
const TEMP_PREFIX: &str = "TorCDF-update-";
/// The installer's Inno Setup id: its uninstall entry tells where TorCDF is installed.
const UNINSTALL_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\{8B08E1FD-149D-46AF-9076-060F5CF0DFC3}_is1";

/// Major, minor, patch.
pub type Version = [u64; 3];

/// "0.2.1" or "v0.2.1"; anything else (pre-releases included) is `None`.
pub fn parse_version(s: &str) -> Option<Version> {
    let s = s.trim();
    let s = s.strip_prefix('v').unwrap_or(s);
    let mut parts = s.split('.').map(|p| p.parse::<u64>().ok());
    let v = [parts.next()??, parts.next()??, parts.next()??];
    parts.next().is_none().then_some(v)
}

/// True when `latest` is newer than the version `current` names.
pub fn is_newer(latest: Version, current: &str) -> bool {
    parse_version(current).is_some_and(|c| latest > c)
}

/// Whether the automatic check should run now: on, and never run before,
/// or a day or more ago (or the clock went back since).
pub fn check_due(enabled: bool, last: Option<u64>, now: u64) -> bool {
    enabled && last.is_none_or(|t| now < t || now - t >= CHECK_EVERY_SECS)
}

/// Seconds since 1970.
pub fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Asset {
    pub name: String,
    #[serde(rename = "browser_download_url")]
    pub url: String,
    #[serde(default)]
    pub size: u64,
}

/// The newest release, as GitHub describes it.
#[derive(Clone, Debug, PartialEq)]
pub struct Release {
    pub version: Version,
    /// "0.3.0".
    pub name: String,
    /// The release notes (Markdown).
    pub notes: String,
    /// The release's page on GitHub.
    pub page: String,
    /// `TorCDF-<version>-setup.exe`, when attached.
    pub setup: Option<Asset>,
    /// `SHA256SUMS.txt`'s address, when attached.
    pub sums: Option<String>,
}

#[derive(Deserialize)]
struct ApiRelease {
    tag_name: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    assets: Vec<Asset>,
}

/// Reads GitHub's answer for the latest release.
pub fn parse_release(json: &[u8]) -> Result<Release, String> {
    let r: ApiRelease = serde_json::from_slice(json).map_err(|e| format!("GitHub's answer could not be read ({e})."))?;
    let version = parse_version(&r.tag_name)
        .ok_or_else(|| format!("The latest release has a version TorCDF does not understand ({}).", r.tag_name))?;
    let name = format!("{}.{}.{}", version[0], version[1], version[2]);
    let ours = |a: &&Asset| a.url.starts_with(DOWNLOAD_PREFIX);
    let setup_name = format!("TorCDF-{name}-setup.exe");
    let setup = r.assets.iter().filter(ours).find(|a| a.name == setup_name).cloned();
    let sums = r.assets.iter().filter(ours).find(|a| a.name == "SHA256SUMS.txt").map(|a| a.url.clone());
    let page = if r.html_url.starts_with("https://github.com/Baran-Oz/TorCDF/") { r.html_url } else { RELEASES_PAGE.into() };
    Ok(Release { version, name, notes: r.body.unwrap_or_default().replace("\r\n", "\n"), page, setup, sums })
}

/// The checksum `SHA256SUMS.txt` lists for `file`, in lower case.
pub fn listed_sum(sums: &str, file: &str) -> Option<String> {
    sums.lines().find_map(|line| {
        let (hash, name) = line.trim().split_once(char::is_whitespace)?;
        let name = name.trim_start().trim_start_matches('*');
        (name == file && hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| hash.to_ascii_lowercase())
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// How the running TorCDF got onto this computer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InstallKind {
    CurrentUser,
    /// In Program Files: the installer asks Windows for permission.
    AllUsers,
    /// Not where the installer put TorCDF (run without installing, or a build).
    Portable,
}

impl InstallKind {
    /// The installer's options: no questions, a progress window, TorCDF
    /// closed if still open, the same install mode, the new version started
    /// at the end. Folder and tasks are the previous install's.
    pub fn setup_args(self) -> &'static [&'static str] {
        match self {
            InstallKind::CurrentUser => {
                &["/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS", "/CURRENTUSER", "/relaunch=1"]
            }
            InstallKind::AllUsers => {
                &["/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS", "/ALLUSERS", "/relaunch=1"]
            }
            InstallKind::Portable => &[],
        }
    }
}

/// Folder identity, as Windows compares paths.
fn dir_key(p: &str) -> String {
    p.trim_end_matches(['\\', '/']).replace('/', "\\").to_lowercase()
}

/// The install kind for TorCDF running from `exe_dir`, given the install
/// folders the per-user and all-users uninstall entries name.
pub fn kind_for(exe_dir: &Path, user: Option<&str>, machine: Option<&str>) -> InstallKind {
    let here = dir_key(&exe_dir.to_string_lossy());
    let same = |loc: Option<&str>| loc.is_some_and(|l| !l.trim().is_empty() && dir_key(l) == here);
    if same(user) {
        InstallKind::CurrentUser
    } else if same(machine) {
        InstallKind::AllUsers
    } else {
        InstallKind::Portable
    }
}

/// How the running TorCDF was installed.
pub fn install_kind() -> InstallKind {
    let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) else {
        return InstallKind::Portable;
    };
    kind_for(&dir, sys::install_location(false).as_deref(), sys::install_location(true).as_deref())
}

/// Asks GitHub for the latest release; also clears installers left in
/// `%TEMP%` by earlier updates.
pub fn check() -> Result<Release, String> {
    remove_old_downloads(&std::env::temp_dir());
    parse_release(&sys::get(LATEST_URL, 4 << 20, None)?)
}

/// Removes `TorCDF-update-<version>` folders in `temp` for versions up to the running one.
fn remove_old_downloads(temp: &Path) {
    let Ok(entries) = std::fs::read_dir(temp) else { return };
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(v) = name.to_str().and_then(|n| n.strip_prefix(TEMP_PREFIX)).and_then(parse_version) else { continue };
        if !is_newer(v, CURRENT) && e.file_type().is_ok_and(|t| t.is_dir()) {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

/// Downloads `r`'s installer into a new folder in `%TEMP%`, after checking
/// it against the release's `SHA256SUMS.txt`. `done` counts the bytes received.
pub fn download(r: &Release, done: &AtomicU64) -> Result<PathBuf, String> {
    let (Some(setup), Some(sums)) = (&r.setup, &r.sums) else {
        return Err("This release has no installer to download. Get it from the release page.".into());
    };
    let sums = sys::get(sums, 1 << 20, None)?;
    let want = listed_sum(&String::from_utf8_lossy(&sums), &setup.name)
        .ok_or("The release's checksum list does not name its installer, so it was not downloaded.")?;
    let bytes = sys::get(&setup.url, 512 << 20, Some(done))?;
    if hex(&sys::sha256(&bytes)?) != want {
        return Err("The download does not match its published checksum, so it was not run.".into());
    }
    let dir = std::env::temp_dir().join(format!("{TEMP_PREFIX}{}", r.name));
    let path = dir.join(&setup.name);
    std::fs::create_dir_all(&dir)
        .and_then(|()| std::fs::write(&path, &bytes))
        .map_err(|e| format!("The installer could not be saved ({e})."))?;
    Ok(path)
}

/// Where an update stands, for the Updates window.
#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    Idle,
    Checking,
    Latest,
    Available(Release),
    Downloading(Release),
    /// What went wrong, and the release being downloaded if it got that far.
    Failed(String, Option<Release>),
    /// The installer has started; TorCDF is closing.
    Installing,
}

/// Something finished.
pub enum Event {
    /// A check ended (`manual`: asked for from the menu or Settings).
    Checked { manual: bool, result: Result<Release, String> },
    Downloaded(Result<PathBuf, String>),
}

pub struct Updater {
    /// The Updates window is open.
    pub open: bool,
    pub status: Status,
    /// A newer release the automatic check found, until "Later".
    pub banner: Option<Release>,
    pub kind: InstallKind,
    /// Bytes of the installer received so far.
    pub received: Arc<AtomicU64>,
    /// A finished download, waiting for a save to end before it runs.
    pub ready: Option<Result<PathBuf, String>>,
    check: Option<(bool, Job<Result<Release, String>>)>,
    download: Option<Job<Result<PathBuf, String>>>,
}

impl Updater {
    pub fn new(kind: InstallKind) -> Updater {
        Updater {
            open: false,
            status: Status::Idle,
            banner: None,
            kind,
            received: Arc::new(AtomicU64::new(0)),
            ready: None,
            check: None,
            download: None,
        }
    }

    pub fn busy(&self) -> bool {
        self.check.is_some() || self.download.is_some() || self.ready.is_some() || self.status == Status::Installing
    }

    /// Starts a check, unless one or a download is running. A manual check
    /// shows its progress in the window.
    pub fn start_check(&mut self, ctx: &egui::Context, manual: bool) {
        if self.download.is_some() || self.ready.is_some() || self.status == Status::Installing {
            return;
        }
        if manual {
            self.status = Status::Checking;
        }
        match &mut self.check {
            // An automatic check already running now reports as asked for.
            Some((m, _)) => *m |= manual,
            None => self.check = Some((manual, Job::spawn(ctx, check))),
        }
    }

    /// Starts downloading `r`'s installer.
    pub fn start_download(&mut self, ctx: &egui::Context, r: Release) {
        if self.busy() {
            return;
        }
        self.received.store(0, Ordering::Relaxed);
        let received = self.received.clone();
        let job_r = r.clone();
        // The window repaints itself while the bytes come in.
        self.download = Some(Job::spawn(ctx, move || download(&job_r, &received)));
        self.status = Status::Downloading(r);
    }

    /// The check or download that finished since last asked, if any.
    pub fn poll(&mut self) -> Option<Event> {
        if let Some((manual, job)) = &self.check
            && let Some(r) = job.poll()
        {
            let manual = *manual;
            self.check = None;
            let result = r.unwrap_or_else(|()| Err("The check stopped unexpectedly.".into()));
            return Some(Event::Checked { manual, result });
        }
        if let Some(job) = &self.download
            && let Some(r) = job.poll()
        {
            self.download = None;
            return Some(Event::Downloaded(r.unwrap_or_else(|()| Err("The download stopped unexpectedly.".into()))));
        }
        None
    }

    /// Takes in a finished check. Returns true when it got an answer
    /// (the time of the last check is then noted).
    pub fn checked(&mut self, manual: bool, result: Result<Release, String>) -> bool {
        match result {
            Ok(r) => {
                let newer = is_newer(r.version, CURRENT);
                if newer && !manual {
                    self.banner = Some(r.clone());
                }
                if manual || newer {
                    self.status = if newer { Status::Available(r) } else { Status::Latest };
                }
                true
            }
            Err(e) => {
                // An automatic check fails quietly (offline, for example).
                if manual {
                    self.status = Status::Failed(e, None);
                }
                false
            }
        }
    }

    /// Runs a downloaded installer. Returns true when it started, and
    /// TorCDF should close.
    pub fn downloaded(&mut self, result: Result<PathBuf, String>) -> bool {
        let release = match &self.status {
            Status::Downloading(r) => Some(r.clone()),
            _ => None,
        };
        let started = result.and_then(|path| {
            std::process::Command::new(&path)
                .args(self.kind.setup_args())
                .spawn()
                .map(drop)
                .map_err(|e| format!("The installer could not be started ({e})."))
        });
        match started {
            Ok(()) => {
                self.status = Status::Installing;
                true
            }
            Err(e) => {
                self.status = Status::Failed(e, release);
                false
            }
        }
    }
}

/// One line of release notes, for showing without a Markdown renderer.
#[derive(Debug, PartialEq)]
pub enum NoteLine {
    Heading(String),
    Bullet(String),
    Text(String),
    Gap,
}

/// Release notes with headings, bullets and paragraphs kept, and Markdown
/// marks (emphasis, code, links' addresses) taken out.
pub fn note_lines(md: &str) -> Vec<NoteLine> {
    let mut out = Vec::new();
    for line in md.lines() {
        let t = line.trim();
        let item = if t.is_empty() {
            if matches!(out.last(), None | Some(NoteLine::Gap)) {
                continue;
            }
            NoteLine::Gap
        } else if let Some(h) = t.strip_prefix('#') {
            NoteLine::Heading(plain(h.trim_start_matches('#').trim()))
        } else if let Some(h) = t.strip_prefix("**").and_then(|h| h.strip_suffix("**")).filter(|h| !h.contains("**")) {
            // A line in bold on its own, as the release notes use for sections.
            NoteLine::Heading(plain(h))
        } else if let Some(b) = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")) {
            NoteLine::Bullet(plain(b))
        } else {
            NoteLine::Text(plain(t))
        };
        out.push(item);
    }
    while matches!(out.last(), Some(NoteLine::Gap)) {
        out.pop();
    }
    out
}

/// `text` without `**`, `__`, backticks, and with `[name](address)` as `name`.
fn plain(text: &str) -> String {
    let mut s = text.replace("**", "").replace("__", "").replace('`', "");
    while let Some(open) = s.find('[') {
        let Some(mid) = s[open..].find("](").map(|i| open + i) else { break };
        let Some(close) = s[mid..].find(')').map(|i| mid + i) else { break };
        s.replace_range(mid..=close, "");
        s.remove(open);
    }
    s
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicU64, Ordering};

    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::Networking::WinHttp::{
        INTERNET_DEFAULT_HTTPS_PORT, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_FLAG_SECURE,
        WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE, WinHttpCloseHandle, WinHttpConnect, WinHttpOpen,
        WinHttpOpenRequest, WinHttpQueryDataAvailable, WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse,
        WinHttpSendRequest, WinHttpSetTimeouts,
    };
    use windows_sys::Win32::Security::Cryptography::{BCRYPT_SHA256_ALG_HANDLE, BCryptHash};
    use windows_sys::Win32::System::Registry::{HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    /// A WinHTTP handle, closed when dropped.
    struct Handle(*mut c_void);

    impl Drop for Handle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: a handle WinHTTP returned, closed once.
                unsafe { WinHttpCloseHandle(self.0) };
            }
        }
    }

    /// The failure of the WinHTTP call just made, in words.
    fn failure() -> String {
        // SAFETY: no arguments.
        let code = unsafe { GetLastError() };
        let what = match code {
            12002 => "the connection timed out",
            12007 => "github.com could not be found; is the computer online?",
            12029 => "github.com could not be reached; is the computer online?",
            12030 | 12031 => "the connection was dropped",
            12175 | 12045 | 12169 => "the secure connection could not be set up",
            _ => "",
        };
        if what.is_empty() {
            format!("Could not reach GitHub (network error {code}).")
        } else {
            format!("Could not reach GitHub: {what}.")
        }
    }

    /// The body of an HTTPS GET of `url` (redirects followed), at most
    /// `limit` bytes; `done` counts the bytes received.
    pub fn get(url: &str, limit: usize, done: Option<&AtomicU64>) -> Result<Vec<u8>, String> {
        let rest = url.strip_prefix("https://").ok_or("Only https addresses are used.")?;
        let (host, path) = match rest.split_once('/') {
            Some((h, p)) => (h, format!("/{p}")),
            None => (rest, "/".to_string()),
        };
        let agent = wide(concat!("TorCDF/", env!("CARGO_PKG_VERSION")));
        let (host_w, path_w, verb) = (wide(host), wide(&path), wide("GET"));
        // GitHub's API asks for this; the file downloads take anything.
        let headers: Vec<u16> =
            if host == "api.github.com" { "Accept: application/vnd.github+json".encode_utf16().collect() } else { Vec::new() };
        // SAFETY: every pointer passed is to a live, NUL-terminated buffer or
        // null where WinHTTP allows it; handles are checked before use and
        // closed by `Handle`, the request before the connection and session.
        unsafe {
            let session = Handle(WinHttpOpen(agent.as_ptr(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, null(), null(), 0));
            if session.0.is_null() {
                return Err(failure());
            }
            WinHttpSetTimeouts(session.0, 15_000, 15_000, 30_000, 30_000);
            let connection = Handle(WinHttpConnect(session.0, host_w.as_ptr(), INTERNET_DEFAULT_HTTPS_PORT, 0));
            if connection.0.is_null() {
                return Err(failure());
            }
            let request = Handle(WinHttpOpenRequest(
                connection.0,
                verb.as_ptr(),
                path_w.as_ptr(),
                null(),
                null(),
                null(),
                WINHTTP_FLAG_SECURE,
            ));
            if request.0.is_null() {
                return Err(failure());
            }
            let (h, hl) = if headers.is_empty() { (null(), 0) } else { (headers.as_ptr(), headers.len() as u32) };
            if WinHttpSendRequest(request.0, h, hl, null(), 0, 0, 0) == 0 || WinHttpReceiveResponse(request.0, null_mut()) == 0 {
                return Err(failure());
            }
            let mut status: u32 = 0;
            let mut len = size_of::<u32>() as u32;
            let ok = WinHttpQueryHeaders(
                request.0,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                null(),
                (&raw mut status).cast(),
                &mut len,
                null_mut(),
            );
            if ok == 0 {
                return Err(failure());
            }
            if status != 200 {
                let why = match status {
                    403 | 429 => "; it limits how often it may be asked, so try again in an hour",
                    404 => "; the release was not found",
                    _ => "",
                };
                return Err(format!("GitHub answered with status {status}{why}."));
            }
            let mut body = Vec::new();
            loop {
                let mut avail: u32 = 0;
                if WinHttpQueryDataAvailable(request.0, &mut avail) == 0 {
                    return Err(failure());
                }
                if avail == 0 {
                    break;
                }
                let start = body.len();
                if start + avail as usize > limit {
                    return Err("The download is larger than expected, so it was stopped.".into());
                }
                body.resize(start + avail as usize, 0);
                let mut read: u32 = 0;
                if WinHttpReadData(request.0, body[start..].as_mut_ptr().cast(), avail, &mut read) == 0 {
                    return Err(failure());
                }
                body.truncate(start + read as usize);
                if let Some(d) = done {
                    d.store(body.len() as u64, Ordering::Relaxed);
                }
            }
            Ok(body)
        }
    }

    pub fn sha256(data: &[u8]) -> Result<[u8; 32], String> {
        let len = u32::try_from(data.len()).map_err(|_| "The download is too large to check.".to_string())?;
        let mut out = [0u8; 32];
        // SAFETY: input and output buffers are live for the call, with the lengths given.
        let status =
            unsafe { BCryptHash(BCRYPT_SHA256_ALG_HANDLE, null(), 0, data.as_ptr(), len, out.as_mut_ptr(), out.len() as u32) };
        if status == 0 { Ok(out) } else { Err(format!("The download's checksum could not be worked out ({status:#x}).")) }
    }

    /// The folder the per-user (`machine` false) or all-users install entry names.
    pub fn install_location(machine: bool) -> Option<String> {
        let root = if machine { HKEY_LOCAL_MACHINE } else { HKEY_CURRENT_USER };
        let key = wide(super::UNINSTALL_KEY);
        let name = wide("InstallLocation");
        let mut buf = vec![0u16; 1024];
        let mut len = (buf.len() * 2) as u32;
        // SAFETY: the buffers outlive the call and `len` is the byte size of `buf`.
        let rc = unsafe {
            RegGetValueW(root, key.as_ptr(), name.as_ptr(), RRF_RT_REG_SZ, null_mut(), buf.as_mut_ptr().cast(), &mut len)
        };
        (rc == 0).then(|| {
            let n = (len as usize / 2).saturating_sub(1).min(buf.len());
            String::from_utf16_lossy(&buf[..n])
        })
    }
}

#[cfg(not(windows))]
mod sys {
    use std::sync::atomic::AtomicU64;

    pub fn get(_url: &str, _limit: usize, _done: Option<&AtomicU64>) -> Result<Vec<u8>, String> {
        Err("Checking for updates works on Windows only.".into())
    }

    pub fn sha256(_data: &[u8]) -> Result<[u8; 32], String> {
        Err("Checksums are worked out on Windows only.".into())
    }

    pub fn install_location(_machine: bool) -> Option<String> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SETUP: &str = "https://github.com/Baran-Oz/TorCDF/releases/download/v0.3.0/TorCDF-0.3.0-setup.exe";
    const SUMS: &str = "https://github.com/Baran-Oz/TorCDF/releases/download/v0.3.0/SHA256SUMS.txt";

    fn release_json(tag: &str, setup_url: &str) -> String {
        serde_json::json!({
            "tag_name": tag,
            "html_url": "https://github.com/Baran-Oz/TorCDF/releases/tag/v0.3.0",
            "body": "## Fixes\r\n\r\n- One",
            "draft": false,
            "assets": [
                { "name": "TorCDF-setup.exe", "browser_download_url": "https://github.com/Baran-Oz/TorCDF/releases/download/v0.3.0/TorCDF-setup.exe", "size": 9 },
                { "name": "TorCDF-0.3.0-setup.exe", "browser_download_url": setup_url, "size": 12345 },
                { "name": "SHA256SUMS.txt", "browser_download_url": SUMS, "size": 300 }
            ]
        })
        .to_string()
    }

    #[test]
    fn versions() {
        assert_eq!(parse_version("v0.2.1"), Some([0, 2, 1]));
        assert_eq!(parse_version(" 1.10.0 "), Some([1, 10, 0]));
        assert_eq!(parse_version("0.3.0-rc1"), None);
        assert_eq!(parse_version("0.3"), None);
        assert_eq!(parse_version("0.3.0.1"), None);
        assert!(is_newer([0, 10, 0], "0.9.9"));
        assert!(is_newer([1, 0, 0], "0.99.0"));
        assert!(!is_newer([0, 2, 1], "0.2.1"));
        assert!(!is_newer([0, 2, 0], "0.2.1"));
        assert!(!is_newer([9, 0, 0], "not a version"));
        assert!(parse_version(CURRENT).is_some(), "the crate version parses");
    }

    #[test]
    fn check_once_a_day_when_on() {
        let now = 1_000_000;
        assert!(check_due(true, None, now));
        assert!(!check_due(false, None, now));
        assert!(!check_due(true, Some(now - 3600), now));
        assert!(check_due(true, Some(now - CHECK_EVERY_SECS), now));
        // The clock went back: check rather than wait for the old time.
        assert!(check_due(true, Some(now + 3600), now));
    }

    #[test]
    fn release_from_github() {
        let r = parse_release(release_json("v0.3.0", SETUP).as_bytes()).unwrap();
        assert_eq!(r.version, [0, 3, 0]);
        assert_eq!(r.name, "0.3.0");
        assert_eq!(r.notes, "## Fixes\n\n- One");
        assert_eq!(r.page, "https://github.com/Baran-Oz/TorCDF/releases/tag/v0.3.0");
        let setup = r.setup.unwrap();
        assert_eq!((setup.name.as_str(), setup.url.as_str(), setup.size), ("TorCDF-0.3.0-setup.exe", SETUP, 12345));
        assert_eq!(r.sums.as_deref(), Some(SUMS));
    }

    #[test]
    fn downloads_only_from_the_project() {
        let r = parse_release(release_json("v0.3.0", "https://example.com/TorCDF-0.3.0-setup.exe").as_bytes()).unwrap();
        assert_eq!(r.setup, None);
        let json = release_json("v0.3.0", SETUP).replace("https://github.com/Baran-Oz/TorCDF/releases/tag", "https://example.com");
        assert_eq!(parse_release(json.as_bytes()).unwrap().page, RELEASES_PAGE);
    }

    #[test]
    fn bad_answers() {
        assert!(parse_release(b"<html>").is_err());
        assert!(parse_release(br#"{"tag_name":"nightly"}"#).unwrap_err().contains("nightly"));
        let bare = parse_release(br#"{"tag_name":"v1.0.0"}"#).unwrap();
        assert_eq!((bare.setup, bare.sums, bare.page.as_str()), (None, None, RELEASES_PAGE));
    }

    #[test]
    fn checksum_lines() {
        let a = "a".repeat(64);
        let b = "B".repeat(64);
        let sums = format!("{a}  TorCDF-setup.exe\n{b} *TorCDF-0.3.0-setup.exe\nxyz  torcdf.exe\n");
        assert_eq!(listed_sum(&sums, "TorCDF-0.3.0-setup.exe"), Some("b".repeat(64)));
        assert_eq!(listed_sum(&sums, "TorCDF-setup.exe"), Some(a));
        assert_eq!(listed_sum(&sums, "torcdf.exe"), None, "not a SHA-256");
        assert_eq!(listed_sum(&sums, "other.exe"), None);
    }

    #[cfg(windows)]
    #[test]
    fn sha256_known_values() {
        assert_eq!(hex(&sys::sha256(b"abc").unwrap()), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(hex(&sys::sha256(b"").unwrap()), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    }

    #[test]
    fn install_kind_from_the_uninstall_entries() {
        let dir = Path::new(r"C:\Program Files\TorCDF");
        assert_eq!(kind_for(dir, None, Some(r"C:\Program Files\TorCDF\")), InstallKind::AllUsers);
        assert_eq!(kind_for(dir, Some(r"c:\program files\torcdf"), None), InstallKind::CurrentUser);
        assert_eq!(kind_for(dir, Some(r"C:\Users\me\AppData\Local\Programs\TorCDF\"), None), InstallKind::Portable);
        assert_eq!(kind_for(Path::new(r"C:\t\tc\release"), None, Some(r"C:\Program Files\TorCDF\")), InstallKind::Portable);
        assert_eq!(kind_for(dir, Some(""), None), InstallKind::Portable);
        assert!(InstallKind::CurrentUser.setup_args().contains(&"/CURRENTUSER"));
        assert!(InstallKind::AllUsers.setup_args().contains(&"/ALLUSERS"));
        for k in [InstallKind::CurrentUser, InstallKind::AllUsers] {
            assert!(k.setup_args().contains(&"/SILENT") && k.setup_args().contains(&"/relaunch=1"));
        }
    }

    #[test]
    fn old_downloads_cleared_newer_kept() {
        let temp = tempfile::tempdir().unwrap();
        let old = temp.path().join(format!("{TEMP_PREFIX}0.0.1"));
        let newer = temp.path().join(format!("{TEMP_PREFIX}999.0.0"));
        let other = temp.path().join(format!("{TEMP_PREFIX}notes"));
        for d in [&old, &newer, &other] {
            std::fs::create_dir(d).unwrap();
            std::fs::write(d.join("TorCDF-setup.exe"), b"x").unwrap();
        }
        remove_old_downloads(temp.path());
        assert!(!old.exists());
        assert!(newer.exists() && other.exists());
    }

    fn release(v: Version) -> Release {
        Release {
            version: v,
            name: format!("{}.{}.{}", v[0], v[1], v[2]),
            notes: String::new(),
            page: RELEASES_PAGE.into(),
            setup: None,
            sums: None,
        }
    }

    #[test]
    fn automatic_check_shows_only_newer_and_stays_quiet_on_failure() {
        let mut u = Updater::new(InstallKind::Portable);
        assert!(u.checked(false, Ok(release(parse_version(CURRENT).unwrap()))));
        assert_eq!((u.banner.is_none(), &u.status), (true, &Status::Idle));
        assert!(!u.checked(false, Err("offline".into())));
        assert_eq!((u.banner.is_none(), &u.status), (true, &Status::Idle));
        let newer = release([999, 0, 0]);
        assert!(u.checked(false, Ok(newer.clone())));
        assert_eq!(u.banner.as_ref(), Some(&newer));
        assert_eq!(u.status, Status::Available(newer));
    }

    #[test]
    fn manual_check_reports_every_outcome() {
        let mut u = Updater::new(InstallKind::Portable);
        u.checked(true, Ok(release(parse_version(CURRENT).unwrap())));
        assert_eq!(u.status, Status::Latest);
        u.checked(true, Err("Could not reach GitHub.".into()));
        assert_eq!(u.status, Status::Failed("Could not reach GitHub.".into(), None));
        u.checked(true, Ok(release([999, 0, 0])));
        assert_eq!(u.status, Status::Available(release([999, 0, 0])));
        assert!(u.banner.is_none(), "the window shows it; no banner as well");
    }

    #[test]
    fn failed_download_keeps_the_release_for_retrying() {
        let mut u = Updater::new(InstallKind::CurrentUser);
        u.status = Status::Downloading(release([999, 0, 0]));
        assert!(!u.downloaded(Err("The download does not match.".into())));
        assert_eq!(u.status, Status::Failed("The download does not match.".into(), Some(release([999, 0, 0]))));
        u.status = Status::Downloading(release([999, 0, 0]));
        assert!(!u.downloaded(Ok(PathBuf::from(r"C:\no\such\setup.exe"))));
        assert!(matches!(&u.status, Status::Failed(e, Some(_)) if e.contains("could not be started")));
    }

    #[test]
    fn notes_without_markdown_marks() {
        let md = "## What's new\n\n\n- **Arrows** follow the [wind](https://x.org/a) (`u`, `v`).\n* Two\nPlain text.\n**Fixed**\n**A** and **B**\n\n";
        assert_eq!(
            note_lines(md),
            [
                NoteLine::Heading("What's new".into()),
                NoteLine::Gap,
                NoteLine::Bullet("Arrows follow the wind (u, v).".into()),
                NoteLine::Bullet("Two".into()),
                NoteLine::Text("Plain text.".into()),
                NoteLine::Heading("Fixed".into()),
                NoteLine::Text("A and B".into()),
            ]
        );
        assert_eq!(plain("[a] and [b](c"), "[a] and [b](c", "unfinished links stay");
    }

    /// Asks GitHub for the latest release. Online only:
    /// `cargo test -p torcdf-app live_ -- --ignored`.
    #[test]
    #[ignore = "uses the network"]
    fn live_check_reads_the_latest_release() {
        let r = check().expect("GitHub answers");
        assert!(r.version >= [0, 2, 1], "{r:?}");
        assert!(r.setup.is_some() && r.sums.is_some(), "{r:?}");
        assert!(!r.notes.is_empty());
    }

    /// Downloads the latest installer and checks it (about 10 MB). Online only.
    #[test]
    #[ignore = "uses the network"]
    fn live_download_matches_its_checksum() {
        let r = check().expect("GitHub answers");
        let done = AtomicU64::new(0);
        let path = download(&r, &done).expect("downloads and checks");
        let size = std::fs::metadata(&path).unwrap().len();
        assert_eq!(size, r.setup.as_ref().unwrap().size);
        assert_eq!(done.load(Ordering::Relaxed), size);
        // A wrong checksum is refused.
        let mut bad = r.clone();
        bad.setup.as_mut().unwrap().url = bad.sums.clone().unwrap();
        assert!(download(&bad, &done).unwrap_err().contains("checksum"));
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn api_address_is_the_projects() {
        assert!(LATEST_URL.contains("/repos/Baran-Oz/TorCDF/"));
        assert!(RELEASES_PAGE.starts_with(crate::ui::windows::HOMEPAGE));
        assert!(DOWNLOAD_PREFIX.starts_with(crate::ui::windows::HOMEPAGE));
    }
}
