//! One private, bounded file per device and emitted SPIR-V module.
//! The directory must be under a trusted parent. Checksums detect accidental
//! corruption, they cannot protect the driver against a hostile same-UID writer.
use ash::{vk, Device};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
};

const MAX: usize = 8 << 20;

pub(super) struct Store {
    dir: PathBuf,
    header: Vec<u8>,
    driver: u32,
    pub hits: usize,
}

impl Store {
    pub fn new(dir: &Path, props: &vk::PhysicalDeviceProperties) -> std::io::Result<Self> {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)?;
        let meta = fs::symlink_metadata(dir)?;
        // SAFETY: geteuid takes no arguments and cannot fail.
        if !meta.is_dir() || meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 {
            return Err(std::io::ErrorKind::PermissionDenied.into());
        }
        let mut header = Vec::new();
        for v in [32u32, 1, props.vendor_id, props.device_id] {
            header.extend(v.to_le_bytes());
        }
        header.extend(props.pipeline_cache_uuid);
        Ok(Self {
            dir: dir.to_owned(),
            header,
            driver: props.driver_version,
            hits: 0,
        })
    }

    fn path(&self, code: &[u32]) -> PathBuf {
        let mut hash = Sha256::new()
            .chain_update(&self.header)
            .chain_update(self.driver.to_le_bytes());
        for word in code {
            hash.update(word.to_le_bytes());
        }
        self.dir.join(format!("{:x}.vk", hash.finalize()))
    }

    fn checksum(path: &Path, data: &[u8]) -> [u8; 32] {
        Sha256::new()
            .chain_update(path.file_name().unwrap_or_default().as_encoded_bytes())
            .chain_update(data)
            .finalize()
            .into()
    }

    fn load(&self, path: &Path) -> Option<Vec<u8>> {
        let f = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .ok()?;
        let meta = f.metadata().ok()?;
        // SAFETY: geteuid has no arguments and cannot fail.
        if !meta.is_file()
            || meta.uid() != unsafe { libc::geteuid() }
            || meta.mode() & 0o077 != 0
            || meta.len() > (MAX + 32) as u64
        {
            return None;
        }
        let mut bytes = Vec::new();
        f.take((MAX + 33) as u64).read_to_end(&mut bytes).ok()?;
        let n = bytes.len().checked_sub(32)?;
        if n > MAX
            || !bytes[..n].starts_with(&self.header)
            || Self::checksum(path, &bytes[..n])[..] != bytes[n..]
        {
            return None;
        }
        bytes.truncate(n);
        Some(bytes)
    }

    fn save(&self, path: &Path, data: &[u8]) -> std::io::Result<()> {
        if data.len() > MAX || !data.starts_with(&self.header) {
            return Ok(());
        }
        let mut f = tempfile::NamedTempFile::new_in(&self.dir)?;
        f.write_all(data)?;
        f.write_all(&Self::checksum(path, data))?;
        f.persist(path)?;
        Ok(())
    }

    pub fn compile(
        &mut self,
        d: &Device,
        code: &[u32],
        mut create: impl FnMut(vk::PipelineCache) -> super::Result<vk::Pipeline>,
    ) -> super::Result<vk::Pipeline> {
        let path = self.path(code);
        let bytes = self.load(&path);
        // SAFETY: the private version-one payload is from this driver and
        // device. The cache is exclusive to this synchronous creation.
        unsafe {
            let info = vk::PipelineCacheCreateInfo::default()
                .initial_data(bytes.as_deref().unwrap_or_default());
            let Ok(cache) = d.create_pipeline_cache(&info, None) else {
                return create(vk::PipelineCache::null());
            };
            let result = create(cache);
            if result.is_ok() {
                if bytes.is_some() {
                    self.hits += 1;
                } else {
                    let mut n = 0;
                    let get = d.fp_v1_0().get_pipeline_cache_data;
                    if get(d.handle(), cache, &mut n, std::ptr::null_mut()) == vk::Result::SUCCESS
                        && n <= MAX
                    {
                        let mut data = vec![0u8; n];
                        if get(d.handle(), cache, &mut n, data.as_mut_ptr().cast())
                            == vk::Result::SUCCESS
                        {
                            let _ = self.save(&path, &data[..n]);
                        }
                    }
                }
            }
            d.destroy_pipeline_cache(cache, None);
            result.or_else(|_| create(vk::PipelineCache::null()))
        }
    }
}

#[test]
fn cache_identity_and_damage() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("private");
    let mut s = Store::new(&root, &Default::default()).unwrap();
    let p = s.path(&[1]);
    assert_ne!(p, s.path(&[2]));
    s.driver += 1;
    assert_ne!(p, s.path(&[1]));
    s.save(&p, &s.header).unwrap();
    assert_eq!(s.load(&p), Some(s.header.clone()));
    let wrong = s.path(&[2]);
    fs::copy(&p, &wrong).unwrap();
    assert!(s.load(&wrong).is_none());
    fs::remove_file(&wrong).unwrap();
    std::os::unix::fs::symlink(&p, &wrong).unwrap();
    assert!(s.load(&wrong).is_none());
    fs::remove_file(&wrong).unwrap();
    let mut data = fs::read(&p).unwrap();
    data[32] ^= 1;
    fs::write(&p, data).unwrap();
    assert!(s.load(&p).is_none());
    fs::write(&p, [0; 12]).unwrap();
    assert!(s.load(&p).is_none());
    assert_eq!(fs::read_dir(root).unwrap().count(), 1);
}
