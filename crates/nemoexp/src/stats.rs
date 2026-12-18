use std::time::Duration;
#[derive(Default)]
pub(crate) struct Stats {
    pub tokens: u64,
    pub routes: u64,
    pub hits: u64,
    pub misses: u64,
    pub zeros: u64,
    pub activations: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub backbone: Duration,
    pub gdp: Duration,
    pub dsa: Duration,
    // Inclusive wall times of parallel branches. They overlap each other
    // and attention, so their sum is not the backbone critical path.
    pub shared_ffn_ns: u128,
    pub latent_proj_ns: u128,
    pub router_ns: u128,
    pub dense_ffn_ns: u128,
    pub expert: Duration,
    pub nvme_io: Duration,
    pub expert_pack: Duration,
    pub pack_verify: Duration,
    pub wait: Duration,
    pub head: Duration,
}
impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ratio = |a: u64, b: u64| a as f64 / b.max(1) as f64;
        let ms = |d: Duration| d.as_secs_f64() * 1000.;
        write!(
            f,
            "expert_hit_rate={:.2}% cold_misses_per_tok={:.3} squared_relu_zero_pct={:.2} \
             mtp_accept_rate={:.2}% backbone_ms={:.2} gdp_ms={:.2} dsa_ms={:.2} \
             shared_ffn_ns={} latent_proj_ns={} router_ns={} dense_ffn_ns={} \
             expert_compute_ms={:.2} nvme_wait_ms={:.2} \
             nvme_io_ms={:.2} expert_pack_ms={:.2} pack_verify_ms={:.2} lm_head_ms={:.2}",
            100. * ratio(self.hits, self.routes),
            ratio(self.misses, self.tokens),
            100. * ratio(self.zeros, self.activations),
            100. * ratio(self.accepted, self.drafted),
            ms(self.backbone),
            ms(self.gdp),
            ms(self.dsa),
            self.shared_ffn_ns,
            self.latent_proj_ns,
            self.router_ns,
            self.dense_ffn_ns,
            ms(self.expert),
            ms(self.wait),
            ms(self.nvme_io),
            ms(self.expert_pack),
            ms(self.pack_verify),
            ms(self.head)
        )
    }
}
