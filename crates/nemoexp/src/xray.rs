//! Offline Nano routing survey. All bitrates are recommendations only.
use super::NemoSession;
use crate::{descriptor::Ffn, Result};
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};

const CATEGORIES: [&str; 8] = [
    "en_everyday",
    "en_world",
    "no_general",
    "nordic_eu",
    "coding",
    "cjk",
    "arabic",
    "other_nonlatin",
];
const KEEP: usize = 5;
pub type Atlas = BTreeMap<String, Vec<String>>;

pub fn builtin() -> Atlas {
    let prompts: [&[&str]; 8] = [
        &[
            "Write a simple recipe for lentil soup with carrots and garlic. How can I thicken it?",
            "How do I adapt a bread recipe for ½ cup of flour and bake it at 200 °C?",
            "How should I store leftovers safely and prevent cross-contamination from raw chicken?",
            "My toddler refuses bedtime. Help me plan a calm routine and a story.",
            "How can parents help a child settle into a new school and make friends?",
            "What first aid steps should I take for a minor kitchen burn? When should I seek help?",
            "Explain how to repair a dripping tap and patch a small hole in drywall.",
            "Plan a family rail journey with luggage and a stroller. What should we pack?",
            "Compare compound interest, emergency savings, and paying down a mortgage.",
        ],
        &[
            "Compare farming and trade in ancient Mesopotamia, the Nile valley and the Indus valley.",
            "Explain the Silk Road, the Abbasid translation movement and the spread of printing from China.",
            "How did the industrial revolution change daily life in Europe and Japan?",
            "Which countries border the Andes? Explain how mountain ranges affect rainfall.",
            "Explain photosynthesis, cell division, DNA and the roles of enzymes in digestion.",
            "Why do planets orbit the Sun? Derive the relation between force and acceleration.",
            "Explain the periodic table, chemical bonds and why acids react with bases.",
            "Write trivia questions on world capitals, classical music, literature, sports and astronomy.",
        ],
        &[
            "Hvordan lager jeg rømmegrøt og får en jevn saus uten klumper? Bruk norske mål.",
            "Hva bør vi pakke til barnehagen når det regner og er kjølig ute?",
            "Kan du forklare dagens nyheter, kommunevalget og hvordan Stortinget fungerer?",
            "Hei! Har du lyst til å bli med på tur fra Ålesund til Ørsta på søndag?",
            "Æ Ø Å og æ ø å blir feil på skjermen. Korleis kan eg endre teiknkoding?",
            "Korleis lagar eg fiskesuppe med grønsaker og litt fløyte til fire personar?",
            "Kva kan eg gjere når barnet mitt ikkje får sove om kvelden?",
            "Eg vil gjerne lese lokale nyhende om skulen, straumprisar og kollektivtilbodet.",
            "Kan du hjelpe meg med å setje opp trådlaust nett heime og ta tryggleikskopi?",
        ],
        &[
            "Hur lagar jag köttbullar med potatismos och lingon till hela familjen?",
            "Hvordan får vi en god hverdag med børn, cykler og fælles måltider i København?",
            "Erkläre die Geschichte der europäischen Städte und die Entstehung der Eisenbahn.",
            "Pourquoi les saisons changent-elles et comment préparer un jardin au printemps ?",
            "¿Cómo se prepara una tortilla española? Explica la receta paso a paso.",
        ],
        &[
            "Write a Rust iterator over &[u8] returning Result<Option<usize>, Error>. Explain lifetimes.",
            "Translate a C loop for (int i=0; i<n; ++i) sum += a[i]; into AArch64 assembly with ldr and add.",
            "Implement binary search in Python and prove its O(log n) complexity with tests.",
            "Write a JavaScript async fetch wrapper with TypeScript generics and error handling.",
            "SELECT customer_id, SUM(total) FROM orders GROUP BY customer_id HAVING COUNT(*) > 2;",
            "Write a POSIX shell pipeline with find, sort, awk and safe quoting for file names.",
            r#"Return a JSON tool call like {"name":"weather","arguments":{"city":"Bergen"}}."#,
            "Prove by induction that Σ k = n(n+1)/2 and explain π, α, β, ≤, ≥ and →.",
        ],
        &[
            "请解释中国古代历史和丝绸之路的起源。","如何给孩子准备健康又美味的早餐？",
            "請說明臺灣的地理環境與氣候特色。","為什麼植物需要陽光才能生長？",
            "日本の歴史と文化について説明してください。","おいしいみそ汁の作り方を教えてください。",
            "한국의 역사와 지리에 대해 설명해 주세요.","아이와 함께 맛있는 아침을 만드는 방법은 무엇인가요?",
        ],
        &[
            "كيف أعد وجبة صحية لعائلتي في المنزل؟","اشرح تاريخ المدن القديمة وطرق التجارة في العالم.",
            "ماذا يحتاج الطفل في أول يوم له في المدرسة؟","لماذا يتغير لون السماء عند غروب الشمس؟",
            "كيف تعمل الحواسيب وما هي أساسيات البرمجة؟",
        ],
        &[
            "बच्चों के लिए पौष्टिक भोजन कैसे बनाएं?","पृथ्वी सूर्य की परिक्रमा क्यों करती है?",
            "Расскажите об истории науки и географии мира.","Как приготовить домашний хлеб для всей семьи?",
            "อธิบายวิธีทำอาหารเช้าให้เด็ก","ทำไมท้องฟ้าจึงเป็นสีฟ้า",
            "איך מכינים ארוחת ערב לכל המשפחה?","הסבר כיצד פועלת מערכת השמש.",
        ]
    ];
    CATEGORIES
        .into_iter()
        .zip(prompts)
        .map(|(k, v)| (k.into(), v.iter().map(|s| s.to_string()).collect()))
        .collect()
}

#[derive(Default, Clone)]
pub(super) struct Signal {
    mass: [f64; 8],
    pub(super) hits: u64,
    prompts: usize,
    last: usize,
}
#[derive(Clone, Copy)]
pub struct Thresholds {
    pub purity: f64,
    pub max_keep_mass: f64,
}

impl Signal {
    fn summary(&self) -> (f64, f64, f64) {
        let keep = self.mass[..KEEP].iter().sum::<f64>();
        let foreign = self.mass[KEEP..].iter().sum::<f64>();
        (
            keep,
            foreign,
            if keep + foreign > 0. {
                foreign / (keep + foreign)
            } else {
                0.
            },
        )
    }
    fn bucket(&self, t: Thresholds, coverage: bool) -> usize {
        let (keep, foreign, purity) = self.summary();
        if keep > t.max_keep_mass {
            return 0;
        }
        if self.prompts < 2 || self.hits < 3 || keep + foreign < 1. {
            return 1;
        }
        if foreign > 0. && purity >= t.purity && coverage {
            2
        } else if keep > 0. {
            0
        } else {
            1
        }
    }
}
const LABELS: [&str; 3] = ["High", "SafeUnknown", "ForeignSpecialist"];
const BPW: [f64; 3] = [3., 2.5, 2.];

type Survey = BTreeMap<usize, Vec<Signal>>;
pub(super) fn survey(engine: &mut NemoSession, probes: &[(usize, Vec<u32>)]) -> Result<Survey> {
    let shared = engine.shared();
    let mut layers: Survey = shared
        .plan
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, (block, _))| block.ffn == Ffn::Moe)
        .map(|(i, _)| (i, vec![Signal::default(); shared.shape.experts]))
        .collect();
    engine.route_path = None;
    engine.graph.stats.trace = Some(Vec::new());
    for (prompt, (category, ids)) in probes.iter().enumerate() {
        engine.reset();
        for chunk in ids.chunks(shared.batch) {
            engine.forward_projected(chunk, true, false)?;
            for &(layer, id, hits, mass, _) in engine
                .graph
                .stats
                .trace
                .as_ref()
                .ok_or("missing router telemetry")?
            {
                if !mass.is_finite() || mass < 0. {
                    return Err("invalid routing mass".into());
                }
                let row = layers
                    .get_mut(&(layer as usize))
                    .and_then(|l| l.get_mut(id as usize))
                    .ok_or("invalid router index")?;
                row.mass[*category] += f64::from(mass);
                row.hits += u64::from(hits);
                if row.last != prompt + 1 && mass > 0. {
                    row.prompts += 1;
                    row.last = prompt + 1;
                }
            }
        }
    }
    let expected = probes
        .iter()
        .map(|(_, ids)| ids.len() as u64 * 10)
        .sum::<u64>();
    for (&layer, rows) in &layers {
        if layer < 40 && rows.iter().map(|r| r.hits).sum::<u64>() != expected {
            return Err(format!("incomplete router telemetry for layer {layer}"));
        }
    }
    Ok(layers)
}

fn memory() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        sched::available_memory().ok()
    }
    #[cfg(target_os = "linux")]
    {
        super::mesh_fleet::live_budget().ok()
    }
}

pub fn profile(
    model: &Path,
    tok: &tokenizer::Tokenizer,
    atlas: Atlas,
    t: Thresholds,
) -> Result<Value> {
    if !(0.0..=1.0).contains(&t.purity) || !t.max_keep_mass.is_finite() || t.max_keep_mass < 0. {
        return Err("purity must be in [0,1] and max keep mass finite and nonnegative".into());
    }
    if tok.n_vocab() != crate::NANO.vocab {
        return Err("expected Nano tokenizer".into());
    }
    if std::env::var_os("OXE_NEMO_PACK_CACHE").is_some() {
        return Err("unset OXE_NEMO_PACK_CACHE to keep profiling read-only".into());
    }
    let mut probes = Vec::new();
    let mut counts = [0usize; 8];
    for (category, prompts) in &atlas {
        let index = CATEGORIES
            .iter()
            .position(|&c| c == category)
            .ok_or_else(|| format!("unknown category {category}"))?;
        for prompt in prompts {
            if prompt.trim().is_empty() || prompt.len() > 16384 || probes.len() >= 4096 {
                return Err("expected 1..16384 bytes per prompt and at most 4096 prompts".into());
            }
            let ids = tok.encode(prompt, false, false);
            if ids.is_empty() || ids.len() > 4096 {
                return Err("expected 1..4096 tokens per probe".into());
            }
            counts[index] += ids.len();
            probes.push((index, ids));
        }
    }
    let ctx = probes
        .iter()
        .map(|(_, ids)| ids.len())
        .max()
        .ok_or("empty atlas")?;
    let mut engine = NemoSession::open_with_memory(
        model,
        ctx,
        memory().ok_or("unknown memory headroom")?,
        false,
        0,
        memory,
    )?;
    let fingerprint = blake3::Hash::from(engine.shared().plan.checkpoint_fingerprint)
        .to_hex()
        .to_string();
    let dense = engine.shared().plan.dense.name();
    let layers = survey(&mut engine, &probes)?;
    drop(engine);
    report(layers, fingerprint, dense, counts, atlas, t)
}

pub(super) fn report(
    layers: Survey,
    fingerprint: String,
    dense: &str,
    counts: [usize; 8],
    atlas: Atlas,
    t: Thresholds,
) -> Result<Value> {
    let coverage = counts[..KEEP].iter().all(|&n| n > 0);
    if !coverage {
        eprintln!("Incomplete protected atlas. ForeignSpecialist disabled.")
    }
    let mut profile = Vec::new();
    let mut total = 0.;
    println!("Layer   High  SafeUnknown  ForeignSpecialist   Saved MiB   Top categories");
    for (layer, experts) in layers {
        let mut bins = [0usize; 3];
        let mut mass = [0.; 8];
        let mut rows = Vec::new();
        let mut saved = 0.;
        for (id, s) in experts.iter().enumerate() {
            let bucket = s.bucket(t, coverage);
            let (keep, foreign, purity) = s.summary();
            bins[bucket] += 1;
            for (dst, v) in mass.iter_mut().zip(s.mass) {
                *dst += v
            }
            saved += (3. - BPW[bucket]) * (2 * crate::NANO.latent * crate::NANO.hidden) as f64
                / 8.
                / 1048576.;
            rows.push(json!({
                "expert_id": id, "category_mass": s.mass,
                "hits": s.hits, "prompts": s.prompts,
                "keep_mass": keep, "foreign_mass": foreign, "foreign_purity": purity,
                "bucket": LABELS[bucket], "bpw": BPW[bucket]
            }));
        }
        let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
        order.sort_by(|&a, &b| mass[b].total_cmp(&mass[a]));
        let top: Vec<_> = order
            .iter()
            .filter(|&&i| mass[i] > 0.)
            .take(2)
            .map(|&i| CATEGORIES[i])
            .collect();
        if layer < 40 && top.is_empty() {
            return Err(format!("no router signal from trunk layer {layer}"));
        }
        println!(
            "{layer:5} {:6} {:12} {:18} {saved:11.2}   {}",
            bins[0],
            bins[1],
            bins[2],
            top.join(", ")
        );
        total += saved;
        profile.push(json!({"layer":layer,"experts":rows,"saved_mib":saved}));
    }
    println!("Projected savings {total:.2} MiB vs uniform 3 bpw expert payload, excluding metadata. MTP layer 40 is unobserved.");
    let atlas_bytes = serde_json::to_vec(&atlas).map_err(|err| err.to_string())?;
    Ok(json!({
        "version": 1, "checkpoint": fingerprint, "dense": dense,
        "categories": CATEGORIES, "category_tokens": counts,
        "atlas_blake3": blake3::hash(&atlas_bytes).to_hex().to_string(),
        "purity": t.purity, "max_keep_mass": t.max_keep_mass,
        "protected_coverage": coverage, "baseline_bpw": 3.0,
        "saved_mib": total, "layers": profile
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conservative_boundaries() {
        let t = Thresholds {
            purity: 0.92,
            max_keep_mass: 0.001,
        };
        let mut s = Signal::default();
        assert_eq!(s.bucket(t, true), 1);
        s.mass[5] = 2.;
        assert_eq!(s.bucket(t, true), 1);
        s.hits = 3;
        s.prompts = 2;
        assert_eq!(s.bucket(t, false), 1);
        assert_eq!(s.bucket(t, true), 2);
        s.mass[0] = 0.001;
        assert_eq!(s.bucket(t, true), 2);
        assert_eq!(s.bucket(Thresholds { purity: 1., ..t }, true), 0);
        s.mass[0] = 0.00101;
        assert_eq!(s.bucket(t, true), 0);
        let atlas = builtin();
        for key in CATEGORIES {
            assert!(atlas[key].len() >= 5)
        }
    }
}
