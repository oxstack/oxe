//! Canonical fixed-width little endian keys. Version strings are length-prefixed.
use crate::Mode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArtifactId(pub [u8; 32]);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceCapsDigest(pub [u8; 32]);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlanKey(pub [u8; 32]);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefillIdentity(pub [u8; 32]);

#[derive(Clone, Copy, Debug)]
pub struct NumericsContract {
    pub mode: Mode,
    pub backend: u32,
    pub kv_layout: u32,
    pub accumulation: u32,
    pub prompt_schedule: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct PlanSpec<'a> {
    pub artifact: ArtifactId,
    pub numerics: NumericsContract,
    pub caps: DeviceCapsDigest,
    pub driver_ver: &'a str,
    pub compiler_ver: &'a str,
    pub shape_bucket: u64,
    pub policy_epoch: u64,
}
impl PlanSpec<'_> {
    pub fn key(&self) -> PlanKey {
        let mut h = blake3::Hasher::new_derive_key("oxe.core.plan.v1");
        let n = self.numerics;
        h.update(&self.artifact.0).update(&[n.mode as u8]);
        for field in [n.backend, n.kv_layout, n.accumulation, n.prompt_schedule] {
            h.update(&field.to_le_bytes());
        }
        h.update(&self.caps.0);
        for version in [self.driver_ver, self.compiler_ver] {
            h.update(&(version.len() as u64).to_le_bytes())
                .update(version.as_bytes());
        }
        h.update(&self.shape_bucket.to_le_bytes())
            .update(&self.policy_epoch.to_le_bytes());
        PlanKey(*h.finalize().as_bytes())
    }
    /// Derive from the actual prefill graph, independent of requested decode speed.
    pub fn prefill(mut self) -> PrefillIdentity {
        self.numerics.mode = Mode::Strict;
        PrefillIdentity(blake3::derive_key("oxe.core.prefill.v1", &self.key().0))
    }
}
#[test]
fn structured_keys() {
    let mut p = PlanSpec {
        artifact: ArtifactId([0; 32]),
        numerics: NumericsContract {
            mode: Mode::Fast,
            backend: 0,
            kv_layout: 0,
            accumulation: 32,
            prompt_schedule: 1,
        },
        caps: DeviceCapsDigest([1; 32]),
        driver_ver: "ab",
        compiler_ver: "c",
        shape_bucket: 1,
        policy_epoch: 2,
    };
    let key = p.key();
    let id = p.prefill();
    p.numerics.mode = Mode::Strict;
    assert_ne!(key, p.key());
    assert_eq!(id, p.prefill());
    p.driver_ver = "a";
    p.compiler_ver = "bc";
    assert_ne!(id, p.prefill());
    let id = p.prefill();
    p.numerics.backend += 1;
    assert_ne!(id, p.prefill());
    let id = p.prefill();
    p.numerics.kv_layout += 1;
    assert_ne!(id, p.prefill());
}
