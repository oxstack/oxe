// SPDX-License-Identifier: MIT
use crate::{check, descriptor::MatrixPlan, invalid, validate::*, Result};
use memmap2::Mmap;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, ops::Range, path::Path};
pub struct Container {
    map: Mmap,
    root: Value,
    records: BTreeMap<String, Record>,
}
struct Record {
    plan: Option<MatrixPlan>,
    parts: BTreeMap<String, Range<usize>>,
}
impl Container {
    /// Check all records and payload digests. The file must not change while mapped.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_admission(path, |_, _| Ok(()))
    }
    /// Allow early rejection from the signed header and mapped file length.
    /// All payload checks still run before an admitted container is returned.
    pub fn open_with_admission(
        path: impl AsRef<Path>,
        admit: impl FnOnce(&Value, u64) -> Result<()>,
    ) -> Result<Self> {
        let map = map(path.as_ref())?;
        check(map.get(..8) == Some(b"FITQ\x01\0\0\0"))?;
        let h = usize::try_from(u64::from_le_bytes(
            map.get(8..16).ok_or_else(invalid)?.try_into().unwrap(),
        ))
        .map_err(|_| invalid())?;
        check(h <= MAX_HEADER && (16 + h).is_multiple_of(64))?;
        let data = map.get(16..16 + h).ok_or_else(invalid)?;
        let end = data.iter().rposition(|&x| x != 32).ok_or_else(invalid)? + 1;
        check(h - end < 64)?;
        let root = header(&data[..end], false)?;
        let meta = &root["meta"];
        check(meta.get("stats").is_none() && meta.get("sizes").is_none())?;
        if let Some(files) = meta.get("source_files") {
            for (name, f) in obj(files)? {
                filename(name)?;
                check(!name.ends_with(".fitq") && obj(f)?.len() == 2)?;
                num(&f["bytes"])?;
                hash(&f["sha256"])?;
            }
        }
        admit(&root, map.len() as u64)?;
        let mut cursor = 16 + h;
        let mut records = BTreeMap::new();
        for (name, r) in obj(&root["tensors"])?.iter().collect::<BTreeMap<_, _>>() {
            let layout = layout(&root, r, false)?;
            let mut parts = BTreeMap::new();
            let mut digest = Sha256::new();
            for (key, (dt, d)) in layout.parts {
                let loc = &r["parts"][&key];
                check(loc.as_array().is_some_and(|a| a.len() == 2))?;
                let aligned = cursor.next_multiple_of(64);
                let len = bytes(&dt, &d)?;
                check(
                    num(&loc[0])? == aligned - 16 - h
                        && num(&loc[1])? == len
                        && map
                            .get(cursor..aligned)
                            .is_some_and(|s| s.iter().all(|&x| x == 0)),
                )?;
                cursor = aligned.checked_add(len).ok_or_else(invalid)?;
                let data = map.get(aligned..cursor).ok_or_else(invalid)?;
                payload(r, &key, data, false)?;
                digest.update(data);
                parts.insert(key, aligned..cursor);
            }
            check(format!("{:x}", digest.finalize()) == meta["tensor_sha256"][name])?;
            records.insert(
                name.clone(),
                Record {
                    plan: layout.plan,
                    parts,
                },
            );
        }
        check(cursor == map.len())?;
        Ok(Self { map, root, records })
    }
    pub fn header(&self) -> &Value {
        &self.root
    }
    pub fn plan(&self, name: &str) -> Option<MatrixPlan> {
        self.records.get(name)?.plan
    }
    pub fn part(&self, name: &str, key: &str) -> Option<&[u8]> {
        self.map
            .get(self.records.get(name)?.parts.get(key)?.clone())
    }
}
impl Container {
    pub fn descriptor(&self, name: &str) -> Result<crate::descriptor::ExpertProjDesc> {
        let rec = self.records.get(name).ok_or_else(invalid)?;
        crate::descriptor::ExpertProjDesc::from_record(
            rec.plan.ok_or_else(invalid)?,
            &self.root["tensors"][name],
            0,
            &rec.parts,
        )
    }
    /// Expand only the FP16 scale vector into caller-owned scratch. Weights stay mapped.
    pub fn projection<'a>(
        &'a self,
        name: &str,
        scratch: &'a mut [f32],
    ) -> Result<crate::cpu::Projection<'a>> {
        let desc = self.descriptor(name)?;
        let scales = self
            .part(name, "s_row")
            .ok_or_else(invalid)?
            .as_chunks::<2>()
            .0;
        check(scratch.len() == scales.len())?;
        for (out, &bytes) in scratch.iter_mut().zip(scales) {
            *out = half::f16::from_le_bytes(bytes).to_f32();
        }
        desc.projection(&self.map, scratch)
    }
}
