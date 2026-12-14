//! Bounded completion queue for the existing I/O workers. Darwin performs
//! positional reads on the submitting worker, with no fixed registrations.
include!("io_common.rs");

pub struct Ring {
    pub inflight: u32,
    depth: u32,
    done: Vec<Completion>,
}
pub struct Completion {
    pub user_data: u64,
    pub res: i32,
}
impl Ring {
    pub fn new(entries: u32) -> io::Result<Self> {
        if !(1..=65536).contains(&entries) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(Self {
            inflight: 0,
            depth: entries,
            done: Vec::with_capacity(entries as usize),
        })
    }
    pub fn with_opts(entries: u32, _: RingOpts) -> io::Result<Self> {
        Self::new(entries)
    }
    /// # Safety
    /// Matches the Linux API. Darwin never retains the supplied buffer.
    pub unsafe fn open_rocket(
        entries: u32,
        _: i32,
        _: *mut u8,
        _: usize,
        _: Option<u32>,
    ) -> io::Result<Self> {
        Self::new(entries)
    }
    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// Matches the Linux API. Darwin never retains the supplied buffer.
    pub unsafe fn open_rocket_with_config(
        entries: u32,
        _: &[i32],
        _: *mut u8,
        _: usize,
        _: Option<u32>,
        _: u32,
        _: bool,
        _: u64,
    ) -> io::Result<Self> {
        Self::new(entries)
    }
    pub fn register_file(&mut self, _: i32) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn register_files(&mut self, _: &[i32]) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
    /// # Safety
    /// Matches the Linux API. No buffer is registered.
    pub unsafe fn register_buffer(&mut self, _: *mut u8, _: usize) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn unregister_buffers(&mut self) -> io::Result<()> {
        Ok(())
    }
    pub fn sq_space(&self) -> u32 {
        self.depth - self.done.len() as u32
    }
    pub fn is_sqpoll(&self) -> bool {
        false
    }
    pub fn is_defer_taskrun(&self) -> bool {
        false
    }
    pub fn has_fixed_file(&self) -> bool {
        false
    }
    pub fn fixed_file_count(&self) -> usize {
        0
    }
    pub fn fixed_buf_len(&self) -> usize {
        0
    }
    pub fn is_fixed_buf_range(&self, _: *const u8, _: u32) -> bool {
        false
    }
    pub fn needs_taskrun(&self) -> bool {
        false
    }
    pub fn enter(&mut self, _: bool) -> io::Result<()> {
        Ok(())
    }
    pub fn reap(&mut self, f: impl FnMut(Completion)) -> u32 {
        let n = self.done.len();
        self.inflight = 0;
        self.done.drain(..).for_each(f);
        n as u32
    }
    /// # Safety
    /// The caller owns a writable buffer of at least len bytes for this call.
    pub unsafe fn push_read(
        &mut self,
        fd: i32,
        buf: *mut u8,
        len: u32,
        off: u64,
        user_data: u64,
    ) -> bool {
        if self.sq_space() == 0 {
            return false;
        }
        let res = if len > i32::MAX as u32 || off > i64::MAX as u64 {
            -libc::EINVAL
        } else {
            loop {
                // SAFETY: buffer supplied by the worker, offsets checked above.
                let n = unsafe { libc::pread(fd, buf.cast(), len as usize, off as i64) };
                if n >= 0 {
                    break n as i32;
                }
                let err = io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::EIO);
                if err != libc::EINTR {
                    break -err;
                }
            }
        };
        self.inflight += 1;
        self.done.push(Completion { res, user_data });
        true
    }
}
