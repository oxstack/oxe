use std::time::Duration;
#[derive(Default)]
pub(crate) struct Stats {
    pub governor: kernels_sys::adaptive::Governor,
    pub union_budget: usize,
    pub pruned: bool,
    pub rendezvous: bool,
    pub rendezvous_batches: u64,
    pub rendezvous_tokens: u64,
    pub rendezvous_unique_experts: u64,
    pub rendezvous_expert_reuses: u64,
    pub rendezvous_weight_bytes_saved: u64,
    pub cohort_hybrid_sessions: u64,
    pub cohort_hybrid_shared_tokens: u64,
    pub cohort_hybrid_kv_bytes_saved: u64,
    #[allow(clippy::type_complexity)]
    pub trace: Option<Vec<(u8, u16, u32, f32, bool)>>,
    pub hmx_experts: u64,
    pub hmx_expert: Duration,
    pub vtcm_steps: u64,
    pub hmx_dsa: Duration,
    pub hmx_dsa_dsp_us: u64,
    pub hmx_gdp_dsp_us: u64,
    pub hmx_dsp_ns: u128,
    pub hmx_marshal_ns: u128,
    pub gdp_proj_ns: u128,
    pub gdp_conv_ns: u128,
    pub gdp_scan_ns: u128,
    pub gdp_glue_ns: u128,
    pub dsa_convert_ns: u128,
    pub dsa_score_ns: u128,
    pub dsa_index_ns: u128,
    pub expert_decode_ns: u128,
    pub expert_act_ns: u128,
    pub detail: bool,
    pub shared_ffn: [u64; 2],
    pub dense_ffn: [u64; 2],
    pub attempted: [u64; 7],
    pub vetoed: [u64; 7],
    pub verified: [u64; 7],
    pub proposals: [u64; 7],
    pub accepts: [u64; 7],
    pub first_reject_outside_draft_vocab: u64,
    pub outside: Duration,
    pub sampling: Duration,
    pub teacher: Duration,
    pub draft: Duration,
    pub committed: u64,
    pub tokens: u64,
    pub fast_sigma: bool,
    pub spectral: bool,
    pub spectral_rows: u64,
    pub spectral_skipped: u64,
    pub route_prefetched: u64,
    #[cfg(target_os = "macos")]
    pub metal_spectral: bool,
    pub w1_sigma_rows_total: u64,
    pub w1_sigma_rows_pruned: u64,
    pub w1_sigma_exact_cs_pruned: u64,
    pub fast_stq: bool,
    pub attn_prefetch_layers: u64,
    pub attn_prefetch_submitted: u64,
    pub attn_prefetch_hits: u64,
    pub attn_hit_streak: u8,
    pub oracle_enqueued: u64,
    pub oracle_hits: u64,
    pub oracle_evicted_unused: u64,
    pub oracle_hit_streak: u8,
    pub stq_routes: u64,
    pub stq_misses: u64,
    pub routes: u64,
    pub hits: u64,
    pub misses: u64,
    pub prefilling: bool,
    pub decode_tokens: u64,
    pub prefill_misses: u64,
    pub distinct_cold_experts: u64,
    pub decode_misses: u64,
    pub draft_resident: Option<usize>,
    pub draft_raw: bool,
    pub miss_budget: Option<usize>,
    pub verify_time: Duration,
    pub draft_time: Duration,
    pub mtp_draft_resident_hits: u64,
    pub mtp_draft_cold_skipped: u64,
    pub miss_gate_checks: u64,
    pub miss_gate_truncations: u64,
    pub miss_gate_lanes_dropped: u64,
    pub miss_gate_cold_reads_saved: u64,
    pub mtp_misses: u64,
    pub zeros: u64,
    pub activations: u64,
    pub verify_union: Option<u64>,
    pub verify_bursts: u64,
    pub verify_rows_total: u64,
    pub verify_unique_experts_total: u64,
    pub verify_cold_misses_total: u64,
    pub mtp_draft_vocab_rows: u64,
    // Per width: bursts, sum of per-layer unions, cold loads.
    pub verify_by_width: Vec<[u64; 3]>,
    pub drafted: u64,
    pub accepted: u64,
    pub episodic_drafts: u64,
    pub episodic_accepted: u64,
    pub fused_mtp_sam_drafts: u64,
    pub fused_mtp_sam_accepted: u64,
    pub backbone: Duration,
    pub gdp: Duration,
    pub dsa: Duration,
    // Disjoint trunk MoE wall intervals, split at the routing join.
    pub moe_prep_wall_ns: u128,
    pub moe_body_wall_ns: u128,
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
impl Stats {
    pub fn record_verify(&mut self, rows: usize, unique: u64, misses: u64) {
        self.verify_bursts += 1;
        self.verify_rows_total += rows as u64;
        self.verify_unique_experts_total += unique;
        self.verify_cold_misses_total += misses;
        if self.verify_by_width.len() < rows {
            self.verify_by_width.resize(rows, [0; 3]);
        }
        let [n, u, m] = &mut self.verify_by_width[rows - 1];
        *n += 1;
        *u += unique;
        *m += misses;
    }
}
impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "mtp_draft_resident_hits={} mtp_draft_cold_skipped={} miss_gate_checks={} miss_gate_truncations={} miss_gate_lanes_dropped={} miss_gate_cold_reads_saved={} draft_ms={:.3} verify_ms={:.3} ", self.mtp_draft_resident_hits,self.mtp_draft_cold_skipped,self.miss_gate_checks,self.miss_gate_truncations,self.miss_gate_lanes_dropped,self.miss_gate_cold_reads_saved, self.draft_time.as_secs_f64()*1000., self.verify_time.as_secs_f64()*1000.)?;
        write!(f, "verify_bursts={} verify_rows_total={} verify_unique_experts_total={} verify_cold_misses_total={} mtp_draft_vocab_rows={} ",
            self.verify_bursts,self.verify_rows_total,self.verify_unique_experts_total,self.verify_cold_misses_total,self.mtp_draft_vocab_rows)?;
        for (i, [n, u, m]) in self.verify_by_width.iter().enumerate() {
            if *n > 0 {
                write!(f, "verify_b{}={n},{u},{m} ", i + 1)?;
            }
        }
        let ratio = |a: u64, b: u64| a as f64 / b.max(1) as f64;
        let ms = |d: Duration| d.as_secs_f64() * 1000.;
        write!(
            f,
            "expert_hit_rate={:.2}% cold_misses_per_tok={:.3} \
             prefill_misses={} distinct_cold_experts={} decode_misses={} mtp_misses={} decode_misses_per_tok={:.3} squared_relu_zero_pct={:.2} \
             mtp_accept_rate={:.2}% fused_mtp_sam_drafts={} fused_mtp_sam_accepted={} episodic_drafts={} episodic_accepted={} backbone_ms={:.2} gdp_ms={:.2} dsa_ms={:.2} \
             moe_prep_wall_ns={} moe_body_wall_ns={} \
             shared_ffn_ns={} latent_proj_ns={} router_ns={} dense_ffn_ns={} \
             expert_compute_ms={:.2} nvme_wait_ms={:.2} \
             nvme_io_ms={:.2} expert_pack_ms={:.2} pack_verify_ms={:.2} lm_head_ms={:.2}",
            100. * ratio(self.hits, self.routes),
            ratio(self.misses, self.tokens),
            self.prefill_misses,
            self.distinct_cold_experts,
            self.decode_misses,
            self.mtp_misses,
            ratio(self.decode_misses, self.decode_tokens),
            100. * ratio(self.zeros, self.activations),
            100. * ratio(self.accepted, self.drafted),
            self.fused_mtp_sam_drafts,
            self.fused_mtp_sam_accepted,
            self.episodic_drafts,self.episodic_accepted,
            ms(self.backbone),
            ms(self.gdp),
            ms(self.dsa),
            self.moe_prep_wall_ns,
            self.moe_body_wall_ns,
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
        )?;
        write!(
            f,
            " hmx_experts={} hmx_expert_ms={:.3} vtcm_draft_steps={} hmx_dsa_ms={:.6} hmx_dsa_dsp_ms={:.3} hmx_gdp_dsp_ms={:.3} hmx_dsp_ns={} hmx_marshal_ns={} gdp_proj_ns={} gdp_conv_ns={} gdp_scan_ns={} gdp_glue_ns={} \
             dsa_convert_ns={} dsa_score_ns={} dsa_index_ns={} \
             expert_decode_ns={} expert_act_ns={}",
            self.hmx_experts,ms(self.hmx_expert),self.vtcm_steps,ms(self.hmx_dsa),self.hmx_dsa_dsp_us as f64/1000.,self.hmx_gdp_dsp_us as f64/1000.,self.hmx_dsp_ns,self.hmx_marshal_ns,self.gdp_proj_ns,
            self.gdp_conv_ns,
            self.gdp_scan_ns,
            self.gdp_glue_ns,
            self.dsa_convert_ns,
            self.dsa_score_ns,
            self.dsa_index_ns,
            self.expert_decode_ns,
            self.expert_act_ns
        )?;
        if self.detail {
            let pct = |[zeros, total]: [u64; 2]| 100. * ratio(zeros, total);
            let ns = |d: Duration| d.as_nanos() / u128::from(self.committed.max(1));
            write!(
                f,
                " shared_ffn_zero_pct={:.2} dense_ffn_zero_pct={:.2} \
                 outside_backbone_ns={} outside_backbone_head_ns={} sampling_ns={} \
                 mtp_draft_ns={} mtp_teacher_ns={} committed={} first_reject_outside_draft_vocab={}",
                pct(self.shared_ffn),
                pct(self.dense_ffn),
                ns(self.outside),
                ns(self.outside.saturating_sub(self.head)),
                ns(self.sampling),
                ns(self.draft),
                ns(self.teacher),
                self.committed,
                self.first_reject_outside_draft_vocab
            )?;
            for i in 0..self.proposals.len() {
                write!(
                    f,
                    " mtp_attempted{}={} mtp_vetoed{}={} mtp_verified{}={}",
                    i + 1,
                    self.attempted[i],
                    i + 1,
                    self.vetoed[i],
                    i + 1,
                    self.verified[i]
                )?;
                write!(f, " d{}={}/{}", i + 1, self.accepts[i], self.proposals[i])?;
            }
        }
        Ok(())
    }
}
