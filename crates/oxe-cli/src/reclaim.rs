//! Best-effort desktop headroom before a supervised model child starts.
use oxe_supervisor::lifecycle::PrepareLaunchMemory;

#[cfg(target_os = "linux")]
pub(super) const PREPARE_LAUNCH_MEMORY: Option<PrepareLaunchMemory> = Some(linux::prepare);
#[cfg(not(target_os = "linux"))]
pub(super) const PREPARE_LAUNCH_MEMORY: Option<PrepareLaunchMemory> = None;

#[cfg(target_os = "linux")]
mod linux {
    use nix::dir::Dir;
    use nix::fcntl::{self, OFlag};
    use nix::libc::{EAGAIN, EINVAL};
    use nix::sys::stat::Mode as FileMode;
    use oxe_control::status::DesktopReclaim;
    use oxe_supervisor::lifecycle::MemorySample;
    use oxe_supervisor::memory::MemorySource;
    use std::cmp::Reverse;
    use std::ffi::OsStr;
    use std::fs::{self, File};
    use std::io::{self, Read, Write};
    use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc, Mutex};
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const MIN_SWAP: u64 = 512 * MIB;
    const MIN_GROUP: u64 = 32 * MIB;
    const HOT_FLOOR: u64 = 192 * MIB;
    const DESKTOP_RESERVE: u64 = 3584 * MIB;

    // Admission already budgets some non-expert allocations. For large models
    // allow another 3 GiB for trunk, KV and drafter growth plus 2.75 GiB of
    // runtime reserve. Do not raise the hard admission threshold.
    fn target_available(required: u64, total: u64) -> u64 {
        let headroom = if required >= 18 << 30 {
            (3072 + 2816) * MIB
        } else {
            2560 * MIB
        };
        required
            .saturating_add(headroom)
            .min(total.saturating_sub(DESKTOP_RESERVE))
    }
    const TIME_LIMIT: Duration = Duration::from_millis(1200);
    const SLICES: [&str; 3] = ["app.slice", "background.slice", "session.slice"];
    const PROTECTED: [&str; 11] = [
        "hyprland",
        "wayland",
        "sway",
        "kwin",
        "mutter",
        "gnome-shell",
        "plasma",
        "pipewire",
        "wireplumber",
        "dbus",
        "xdg-desktop-portal",
    ];
    const CONTROL_FLAGS: OFlag = OFlag::O_CLOEXEC
        .union(OFlag::O_NOFOLLOW)
        .union(OFlag::O_NONBLOCK);
    const DIRECTORY_FLAGS: OFlag = CONTROL_FLAGS.union(OFlag::O_DIRECTORY);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        Auto,
        On,
        Off,
    }

    impl Mode {
        fn parse(value: Option<&str>) -> Self {
            match value.map(str::trim) {
                None => Self::Auto,
                Some(value) if value.eq_ignore_ascii_case("auto") => Self::Auto,
                Some(value) if value.eq_ignore_ascii_case("on") => Self::On,
                _ => Self::Off,
            }
        }
    }

    pub(super) fn prepare(
        required: u64,
        sample: MemorySample,
    ) -> (MemorySample, Option<DesktopReclaim>) {
        let mode = match std::env::var("OXE_DESKTOP_RECLAIM") {
            Ok(value) => Mode::parse(Some(&value)),
            Err(std::env::VarError::NotPresent) => Mode::Auto,
            Err(std::env::VarError::NotUnicode(_)) => Mode::Off,
        };
        let uid = nix::unistd::geteuid().as_raw();
        if mode == Mode::Off || uid == 0 {
            return (sample, None);
        }
        let started = Instant::now();
        let deadline = started + TIME_LIMIT;
        let proc_root = Path::new("/proc");
        let Some(reclaim) =
            Desktop::detect(Path::new("/sys/fs/cgroup"), proc_root, uid, mode, required)
        else {
            return (sample, None);
        };
        if Instant::now() >= deadline {
            return (sample, None);
        }
        let before = reclaim.before;
        let (done, completed) = mpsc::sync_channel(1);
        let wrote = Arc::new(AtomicBool::new(false));
        let worker_wrote = wrote.clone();
        static ACTIVE: Mutex<()> = Mutex::new(());
        // A synchronous kernel write may outlive the startup budget. Only one
        // worker may issue writes, and it checks the deadline before each one.
        if std::thread::Builder::new()
            .name("oxe-desktop-reclaim".into())
            .spawn(move || {
                if let Ok(_guard) = ACTIVE.try_lock() {
                    reclaim.run(
                        deadline,
                        || {
                            meminfo_value(
                                &fs::read_to_string(proc_root.join("meminfo")).ok()?,
                                "MemAvailable",
                            )
                        },
                        |dir, bytes, end| {
                            if write_reclaim(dir, bytes, end) {
                                worker_wrote.store(true, Ordering::Relaxed);
                            }
                        },
                    );
                }
                let _ = done.send(worker_wrote.load(Ordering::Relaxed));
            })
            .is_err()
        {
            return (sample, None);
        }
        if completed.recv_timeout(deadline.saturating_duration_since(Instant::now())) == Ok(false) {
            return (sample, None);
        }
        let Ok(after) = MemorySource::default().sample() else {
            return (sample, None);
        };
        let event = wrote.load(Ordering::Relaxed).then(|| DesktopReclaim {
            freed_mib: after.available_bytes.saturating_sub(before) / MIB,
            before_mib: before / MIB,
            after_mib: after.available_bytes / MIB,
            elapsed_ms: started.elapsed().as_millis() as u64,
            oxe_swap_bytes: after.swap_current_bytes,
        });
        if let Some(e) = event.filter(|e| e.freed_mib >= MIN_GROUP / MIB) {
            eprintln!(
                "oxe serve: reclaimed desktop headroom +{} MiB (MemAvailable {} -> {} MiB in {} ms, oxe swap={} bytes)",
                e.freed_mib, e.before_mib, e.after_mib, e.elapsed_ms, e.oxe_swap_bytes,
            );
        }
        (after, event)
    }

    struct Desktop {
        user_dir: File,
        user_path: PathBuf,
        own_path: PathBuf,
        before: u64,
        target: u64,
    }

    impl Desktop {
        fn detect(
            cgroup_root: &Path,
            proc_root: &Path,
            uid: u32,
            mode: Mode,
            required: u64,
        ) -> Option<Self> {
            if mode == Mode::Off || required == 0 {
                return None;
            }
            let meminfo = fs::read_to_string(proc_root.join("meminfo")).ok()?;
            let before = meminfo_value(&meminfo, "MemAvailable")?;
            let total = meminfo_value(&meminfo, "MemTotal")?;
            let target = target_available(required, total);
            if required > total
                || before >= target
                || (mode == Mode::Auto && meminfo_value(&meminfo, "SwapFree")? < MIN_SWAP)
            {
                return None;
            }
            let own_path = cgroup_path(&fs::read_to_string(proc_root.join("self/cgroup")).ok()?)?;
            let user_unit = format!("user@{uid}.service");
            let user_path = own_path
                .ancestors()
                .skip(1)
                .find(|path| path.file_name() == Some(OsStr::new(&user_unit)))?;
            // Resolve one component at a time. Directory descriptors keep all
            // subsequent opens anchored even if entries are renamed mid-scan.
            let root =
                File::from(fcntl::open(cgroup_root, DIRECTORY_FLAGS, FileMode::empty()).ok()?);
            let user_dir = descend(root, user_path)?;
            let own_dir = descend(
                user_dir.try_clone().ok()?,
                own_path.strip_prefix(user_path).ok()?,
            )?;
            let swap_zero =
                read_control(&own_dir, "memory.swap.max").is_some_and(|v| v.trim() == "0");
            if mode == Mode::Auto && !swap_zero {
                return None;
            }
            Some(Self {
                user_dir,
                user_path: user_path.to_owned(),
                own_path,
                before,
                target,
            })
        }

        fn run(
            &self,
            deadline: Instant,
            mut available: impl FnMut() -> Option<u64>,
            mut write: impl FnMut(&File, u64, Instant),
        ) {
            for slice in SLICES {
                if Instant::now() >= deadline || available().is_none_or(|n| n >= self.target) {
                    return;
                }
                let Some(slice_dir) = open_dir(&self.user_dir, OsStr::new(slice)) else {
                    continue;
                };
                let Ok(mut entries) =
                    Dir::openat(&slice_dir, ".", DIRECTORY_FLAGS, FileMode::empty())
                else {
                    continue;
                };
                let mut candidates = Vec::new();
                for entry in entries.iter().flatten() {
                    if Instant::now() >= deadline {
                        return;
                    }
                    let name = OsStr::from_bytes(entry.file_name().to_bytes());
                    if name == "." || name == ".." {
                        continue;
                    }
                    let path = self.user_path.join(slice).join(name);
                    if path.starts_with(&self.own_path) || self.own_path.starts_with(&path) {
                        continue;
                    }
                    if let Some((_, current)) = candidate(&slice_dir, name) {
                        candidates.push((Reverse(current), name.to_owned()));
                    }
                }
                candidates.sort_unstable();
                for (_, name) in candidates {
                    if Instant::now() >= deadline {
                        return;
                    }
                    let Some(free) = available() else { return };
                    let deficit = self.target.saturating_sub(free);
                    if deficit == 0 {
                        return;
                    }
                    if let Some((dir, current)) = candidate(&slice_dir, &name) {
                        let bytes = reclaimable(current, &name).min(deficit);
                        if bytes > 0 && Instant::now() < deadline {
                            write(&dir, bytes, deadline);
                        }
                    }
                }
            }
        }
    }

    fn cgroup_path(text: &str) -> Option<PathBuf> {
        let mut unified = text.lines().filter_map(|line| line.strip_prefix("0::"));
        let relative = unified.next()?.strip_prefix('/')?;
        if unified.next().is_some()
            || relative
                .split('/')
                .any(|part| matches!(part, "" | "." | "..") || part.contains('\0'))
        {
            return None;
        }
        Some(PathBuf::from(relative))
    }

    fn meminfo_value(text: &str, key: &str) -> Option<u64> {
        let mut matches = text.lines().filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            (name == key).then_some(value)
        });
        let mut words = matches.next()?.split_ascii_whitespace();
        let bytes = decimal(words.next()?)?.checked_mul(1024)?;
        (words.next() == Some("kB") && words.next().is_none() && matches.next().is_none())
            .then_some(bytes)
    }

    fn decimal(value: &str) -> Option<u64> {
        if value.bytes().all(|byte| byte.is_ascii_digit()) {
            value.parse().ok()
        } else {
            None
        }
    }

    fn open_dir(parent: &File, name: &OsStr) -> Option<File> {
        // O_DIRECTORY with O_NOFOLLOW gives the symlink_metadata().is_dir()
        // check at open time, including when an entry is replaced concurrently.
        fcntl::openat(parent, name, DIRECTORY_FLAGS, FileMode::empty())
            .ok()
            .map(File::from)
    }

    fn descend(root: File, relative: &Path) -> Option<File> {
        relative
            .iter()
            .try_fold(root, |dir, name| open_dir(&dir, name))
    }

    fn control(dir: &File, name: &str, access: OFlag) -> Option<File> {
        let file =
            File::from(fcntl::openat(dir, name, CONTROL_FLAGS | access, FileMode::empty()).ok()?);
        file.metadata().ok()?.is_file().then_some(file)
    }

    fn read_control(dir: &File, name: &str) -> Option<String> {
        let mut text = String::new();
        control(dir, name, OFlag::O_RDONLY)?
            .take(64)
            .read_to_string(&mut text)
            .ok()?;
        Some(text)
    }

    fn candidate(slice: &File, name: &OsStr) -> Option<(File, u64)> {
        let bytes = name.as_bytes();
        if bytes.starts_with(b"oxa-local-") && bytes.ends_with(b".scope") {
            return None;
        }
        let dir = open_dir(slice, name)?;
        if dir.metadata().ok()?.uid() != nix::unistd::geteuid().as_raw() {
            return None;
        }
        let current = decimal(read_control(&dir, "memory.current")?.trim())?;
        (current >= MIN_GROUP).then_some((dir, current))
    }

    fn reclaimable(current: u64, name: &OsStr) -> u64 {
        let name = name.to_string_lossy().to_ascii_lowercase();
        if PROTECTED.iter().any(|part| name.contains(part)) {
            current.saturating_sub(HOT_FLOOR)
        } else {
            (u128::from(current) * 85 / 100) as u64
        }
    }

    fn write_reclaim(dir: &File, bytes: u64, deadline: Instant) -> bool {
        control(dir, "memory.reclaim", OFlag::O_WRONLY).is_some_and(|mut file| {
            reclaim_with(bytes, deadline, |command| file.write(command.as_bytes()))
        })
    }

    fn reclaim_with(
        bytes: u64,
        deadline: Instant,
        mut write: impl FnMut(&str) -> io::Result<usize>,
    ) -> bool {
        if Instant::now() >= deadline {
            return false;
        }
        let mut result = write(&format!("{bytes} swappiness=200\n"));
        if result
            .as_ref()
            .is_err_and(|err| err.raw_os_error() == Some(EINVAL))
            && Instant::now() < deadline
        {
            result = write(&format!("{bytes}\n"));
        }
        // EAGAIN may have reclaimed some memory. Like denied, busy or removed
        // groups, it is non-fatal. The next candidate rechecks MemAvailable.
        result.is_ok() || result.is_err_and(|err| err.raw_os_error() == Some(EAGAIN))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::cell::Cell;
        use std::os::unix::fs::symlink;

        const USER: &str = "user.slice/user-1000.slice/user@1000.service";
        const FREE: u64 = 16 * 1024 * MIB;
        const REQUIRED: u64 = FREE + 1024 * MIB;

        struct Fixture {
            _temp: tempfile::TempDir,
            cgroup: PathBuf,
            proc: PathBuf,
        }

        impl Fixture {
            fn new(own: &str) -> Self {
                let temp = tempfile::tempdir().unwrap();
                let cgroup = temp.path().join("cgroup");
                let proc = temp.path().join("proc");
                fs::create_dir_all(proc.join("self")).unwrap();
                fs::write(proc.join("self/cgroup"), format!("0::/{USER}/{own}\n")).unwrap();
                let fixture = Self {
                    _temp: temp,
                    cgroup,
                    proc,
                };
                let group = fixture.group(own, 1024 * MIB);
                fs::write(group.join("memory.swap.max"), "0\n").unwrap();
                fixture.meminfo(FREE, MIN_SWAP);
                fixture
            }

            fn group(&self, name: &str, bytes: u64) -> PathBuf {
                let group = self.cgroup.join(USER).join(name);
                fs::create_dir_all(&group).unwrap();
                fs::write(group.join("memory.current"), format!("{bytes}\n")).unwrap();
                fs::write(group.join("memory.reclaim"), "").unwrap();
                fs::write(group.join("name"), name).unwrap();
                group
            }

            fn meminfo(&self, available: u64, swap: u64) {
                fs::write(
                    self.proc.join("meminfo"),
                    format!(
                        "MemTotal: 33554432 kB\nMemAvailable: {} kB\nSwapFree: {} kB\n",
                        available / 1024,
                        swap / 1024
                    ),
                )
                .unwrap();
            }

            fn detect(&self, mode: Mode) -> Option<Desktop> {
                Desktop::detect(&self.cgroup, &self.proc, 1000, mode, REQUIRED)
            }
        }

        fn request(group: &Path) -> String {
            fs::read_to_string(group.join("memory.reclaim")).unwrap()
        }

        fn deadline() -> Instant {
            Instant::now() + Duration::from_secs(5)
        }

        fn run_all(desktop: Desktop) {
            desktop.run(
                deadline(),
                || Some(FREE),
                |dir, bytes, end| {
                    write_reclaim(dir, bytes, end);
                },
            );
        }

        #[test]
        fn scans_largest_first_per_slice_and_excludes_own_cgroup_relatives() {
            for own in ["app.slice/oxe.service", "app.slice/oxe.service/inner"] {
                let fixture = Fixture::new(own);
                let oxe = fixture.group("app.slice/oxe.service", 2048 * MIB);
                let descendant = fixture.group("app.slice/oxe.service/inner/deep", 4096 * MIB);
                let small = fixture.group("app.slice/small.scope", 96 * MIB);
                let large = fixture.group("app.slice/large.scope", 512 * MIB);
                let background = fixture.group("background.slice/worker.scope", 1024 * MIB);
                let session = fixture.group("session.slice/worker.scope", 2048 * MIB);
                let tiny = fixture.group("app.slice/tiny.scope", 32 * MIB - 1);
                let hibernated =
                    fixture.group("app.slice/oxa-local-chat-42-abcd.scope", 4096 * MIB);
                let mut seen = Vec::new();
                fixture.detect(Mode::Auto).unwrap().run(
                    deadline(),
                    || Some(FREE),
                    |dir, bytes, end| {
                        seen.push(read_control(dir, "name").unwrap());
                        write_reclaim(dir, bytes, end);
                    },
                );
                assert_eq!(
                    seen,
                    [
                        "app.slice/large.scope",
                        "app.slice/small.scope",
                        "background.slice/worker.scope",
                        "session.slice/worker.scope"
                    ]
                );
                assert_eq!(request(&oxe), "");
                assert_eq!(request(&descendant), "");
                assert_eq!(request(&tiny), "");
                assert_eq!(request(&hibernated), "");
                for (group, current) in [
                    (small, 96),
                    (large, 512),
                    (background, 1024),
                    (session, 2048),
                ] {
                    assert_eq!(
                        request(&group),
                        format!("{} swappiness=200\n", current * MIB * 85 / 100)
                    );
                }
            }

            let fixture = Fixture::new("app.slice");
            let descendant = fixture.group("app.slice/oxe-child.scope", 1024 * MIB);
            run_all(fixture.detect(Mode::Auto).unwrap());
            assert_eq!(request(&descendant), "");
        }

        #[test]
        fn app_headroom_skips_remaining_cgroups_and_slices() {
            let fixture = Fixture::new("app.slice/oxe.service");
            let large = fixture.group("app.slice/large.scope", 1024 * MIB);
            let small = fixture.group("app.slice/small.scope", 512 * MIB);
            let background = fixture.group("background.slice/larger.scope", 2048 * MIB);
            let session = fixture.group("session.slice/largest.scope", 4096 * MIB);
            let desktop = fixture.detect(Mode::Auto).unwrap();
            let free = Cell::new(desktop.target - 128 * MIB);
            desktop.run(
                deadline(),
                || Some(free.get()),
                |dir, bytes, end| {
                    write_reclaim(dir, bytes, end);
                    // Even EAGAIN may have reclaimed some memory, so the decision uses MemAvailable.
                    free.set(desktop.target);
                },
            );
            assert_eq!(request(&large), format!("{} swappiness=200\n", 128 * MIB));
            for other in [small, background, session] {
                assert_eq!(request(&other), "");
            }
        }

        #[test]
        fn protected_groups_keep_a_192_mib_request_floor() {
            let fixture = Fixture::new("app.slice/oxe.service");
            let compositor = fixture.group("session.slice/HyPrLaNd.scope", 256 * MIB);
            let audio = fixture.group("session.slice/PiPeWiRe.service", 192 * MIB);
            run_all(fixture.detect(Mode::Auto).unwrap());
            assert_eq!(
                request(&compositor),
                format!("{} swappiness=200\n", 64 * MIB)
            );
            assert_eq!(request(&audio), "");
            for part in PROTECTED {
                let name = format!("app-{}.scope", part.to_ascii_uppercase());
                assert_eq!(reclaimable(300 * MIB, OsStr::new(&name)), 108 * MIB);
            }
        }

        #[test]
        fn symlinks_in_directories_and_control_files_are_ignored() {
            let fixture = Fixture::new("app.slice/oxe.service");
            let external = fixture.group("unrelated.slice/outside.scope", 1024 * MIB);
            let file_link = fixture.group("app.slice/file-link.scope", 512 * MIB);
            let current_link = fixture.group("app.slice/current-link.scope", 512 * MIB);
            let user = fixture.cgroup.join(USER);
            symlink(&external, user.join("app.slice/dir-link.scope")).unwrap();
            symlink(user.join("unrelated.slice"), user.join("background.slice")).unwrap();
            fs::remove_file(file_link.join("memory.reclaim")).unwrap();
            symlink(
                external.join("memory.reclaim"),
                file_link.join("memory.reclaim"),
            )
            .unwrap();
            fs::remove_file(current_link.join("memory.current")).unwrap();
            symlink(
                external.join("memory.current"),
                current_link.join("memory.current"),
            )
            .unwrap();
            run_all(fixture.detect(Mode::Auto).unwrap());
            assert_eq!(request(&external), "");
            assert_eq!(request(&current_link), "");

            symlink(user.join("app.slice"), user.join("alias.slice")).unwrap();
            fs::write(
                fixture.proc.join("self/cgroup"),
                format!("0::/{USER}/alias.slice/oxe.service\n"),
            )
            .unwrap();
            assert!(fixture.detect(Mode::On).is_none());
        }

        #[test]
        fn only_einval_retries_with_plain_bytes() {
            for errno in [
                EINVAL,
                nix::libc::EAGAIN,
                nix::libc::EACCES,
                nix::libc::EPERM,
                nix::libc::ENOENT,
                nix::libc::EBUSY,
            ] {
                let mut writes = Vec::new();
                let reached_kernel = reclaim_with(42, deadline(), |command| {
                    writes.push(command.to_owned());
                    if writes.len() == 1 {
                        Err(io::Error::from_raw_os_error(errno))
                    } else {
                        Ok(command.len())
                    }
                });
                assert_eq!(reached_kernel, matches!(errno, EINVAL | EAGAIN));
                if errno == EINVAL {
                    assert_eq!(writes, ["42 swappiness=200\n", "42\n"]);
                } else {
                    assert_eq!(writes, ["42 swappiness=200\n"]);
                }
            }
        }

        #[test]
        fn expired_deadline_prevents_writes() {
            let fixture = Fixture::new("app.slice/oxe.service");
            fixture.group("app.slice/other.scope", 512 * MIB);
            fixture.detect(Mode::Auto).unwrap().run(
                Instant::now(),
                || Some(FREE),
                |_, _, _| {
                    panic!("reclaim after deadline");
                },
            );
            reclaim_with(42, Instant::now(), |_| panic!("write after deadline"));
        }

        #[test]
        fn large_launch_at_23_gib_reclaims_only_to_the_desktop_cap() {
            let fixture = Fixture::new("app.slice/oxe.service");
            let required = 20_800 * MIB;
            fixture.meminfo(23 << 30, MIN_SWAP);
            let desktop =
                Desktop::detect(&fixture.cgroup, &fixture.proc, 1000, Mode::Auto, required)
                    .unwrap();
            assert_eq!(desktop.target, 26_688 * MIB);
            assert_eq!(
                target_available(29 << 30, 32 << 30),
                (32 << 30) - DESKTOP_RESERVE
            );
            assert_eq!(target_available(8 << 30, 16 << 30), 10_752 * MIB);
            assert_eq!(target_available(u64::MAX, 1), 0);
            fixture.meminfo(desktop.target, MIN_SWAP);
            assert!(
                Desktop::detect(&fixture.cgroup, &fixture.proc, 1000, Mode::Auto, required)
                    .is_none()
            );
        }

        #[test]
        fn mode_and_swap_gates_and_sufficient_headroom() {
            let fixture = Fixture::new("app.slice/oxe.service");
            let swap = fixture
                .cgroup
                .join(USER)
                .join("app.slice/oxe.service/memory.swap.max");
            assert!(fixture.detect(Mode::parse(None)).is_some());
            assert!(fixture.detect(Mode::parse(Some("off"))).is_none());
            assert!(fixture.detect(Mode::parse(Some("typo"))).is_none());
            for limit in ["max", "1", "00"] {
                fs::write(&swap, limit).unwrap();
                assert!(fixture.detect(Mode::Auto).is_none());
                assert!(fixture.detect(Mode::parse(Some("on"))).is_some());
            }
            fs::write(swap, "0\n").unwrap();
            fixture.meminfo(FREE, MIN_SWAP - 1024);
            assert!(fixture.detect(Mode::Auto).is_none());
            assert!(fixture.detect(Mode::On).is_some());
            fixture.meminfo(target_available(REQUIRED, 32 << 30), MIN_SWAP);
            assert!(fixture.detect(Mode::Auto).is_none());
            assert!(fixture.detect(Mode::On).is_none());
        }

        #[test]
        fn parses_exact_unified_cgroup_path() {
            assert_eq!(
                cgroup_path(&format!(
                    "8:cpu:/elsewhere\n0::/{USER}/app.slice/oxe.service\n"
                )),
                Some(Path::new(USER).join("app.slice/oxe.service"))
            );
            for invalid in [
                "1::/x",
                "0::x",
                "0::/",
                "0:://x",
                "0::/x/../y",
                "0::/./x",
                "0::/x\n0::/y",
                "0::/x//y",
                "0::/x\0y",
            ] {
                assert_eq!(cgroup_path(invalid), None, "{invalid:?}");
            }
        }

        #[test]
        fn parses_meminfo_keys_units_and_range_exactly() {
            let valid = "MemAvailableExtra: 7 kB\nMemAvailable: 123 kB\nSwapFree:\t524288 kB\n";
            assert_eq!(meminfo_value(valid, "MemAvailable"), Some(123 * 1024));
            assert_eq!(meminfo_value(valid, "SwapFree"), Some(MIN_SWAP));
            for invalid in [
                "",
                "MemAvailableExtra: 7 kB",
                "MemAvailable: 123",
                "MemAvailable: 123 KiB",
                "MemAvailable: +123 kB",
                "MemAvailable: 123 kB trailing",
                "MemAvailable: 18446744073709551615 kB",
                "MemAvailable: 123 kB\nMemAvailable: 456 kB",
            ] {
                assert_eq!(meminfo_value(invalid, "MemAvailable"), None, "{invalid:?}");
            }
        }
    }
}
