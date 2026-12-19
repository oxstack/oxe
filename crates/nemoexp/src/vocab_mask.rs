//! Conservative, decoded-piece classification and local MTP scoring.
//! Never restrict the target distribution or modify the embedding matrix.
use crate::weights::{Matrix, SubsetScratch};
use icu_properties::{
    props::{GeneralCategory, GeneralCategoryGroup, Script},
    CodePointMapData,
};
use rayon::prelude::*;
use tokenizer::{attr, Tokenizer};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialOrd, PartialEq)]
pub enum Class {
    Special,
    Ascii,
    Latin,
    Symbols,
    Bytes,
    Mixed,
    Cjk,
    Arabic,
    Cyrillic,
    Indic,
    OtherNonLatin,
}
impl Class {
    pub fn skip(self) -> bool {
        matches!(
            self,
            Self::Cjk | Self::Arabic | Self::Cyrillic | Self::Indic | Self::OtherNonLatin
        )
    }
}

pub fn classify(bytes: &[u8], special: bool) -> Class {
    use Class::*;
    if special || bytes.is_empty() || (bytes.starts_with(b"<") && bytes.ends_with(b">")) {
        return Special;
    }
    if bytes.is_ascii() {
        return Ascii;
    }
    let Ok(text) = std::str::from_utf8(bytes) else {
        return Bytes;
    };
    let scripts = CodePointMapData::<Script>::new();
    let categories = CodePointMapData::<GeneralCategory>::new();
    let mut foreign = None;
    let mut latin = false;
    let mut protected = false;
    for c in text.chars() {
        let script = scripts.get(c);
        let category = categories.get(c);
        if GeneralCategoryGroup::Mark.contains(category) {
            // Combining marks are part of the preceding letter.
            continue;
        }
        if !GeneralCategoryGroup::Letter.contains(category) {
            protected = true;
        } else if script == Script::Latin {
            latin = true;
        } else if matches!(
            script,
            Script::Common | Script::Unknown | Script::Inherited | Script::Greek
        ) {
            protected = true;
        } else {
            let group = match script {
                Script::Han
                | Script::Hiragana
                | Script::Katakana
                | Script::Hangul
                | Script::Bopomofo => Cjk,
                Script::Arabic => Arabic,
                Script::Cyrillic => Cyrillic,
                Script::Devanagari
                | Script::Gujarati
                | Script::Bengali
                | Script::Gurmukhi
                | Script::Tamil
                | Script::Kannada
                | Script::Telugu
                | Script::Malayalam
                | Script::Oriya
                | Script::Sinhala => Indic,
                _ => OtherNonLatin,
            };
            foreign = Some(match foreign {
                Some(prev) if prev != group => OtherNonLatin,
                _ => group,
            });
        }
    }
    match foreign {
        Some(_) if latin || protected => Mixed,
        Some(group) => group,
        None if latin => Latin,
        None => Symbols,
    }
}
pub fn classes(tok: &Tokenizer) -> Vec<Class> {
    (0..tok.n_vocab())
        .map(|i| {
            let id = i as u32;
            let special = tok.token_attr(id)
                & (attr::CONTROL | attr::USER_DEFINED | attr::UNKNOWN | attr::UNUSED | attr::BYTE)
                != 0
                || tok.is_eog(id);
            classify(&tok.piece(id, true), special)
        })
        .collect()
}

pub(crate) struct ActiveHead {
    groups: Vec<usize>,
    skip: Vec<bool>,
    scratch: SubsetScratch,
    scores: Vec<f32>,
    native: Vec<Vec<f32>>,
}
impl ActiveHead {
    pub fn new(head: &Matrix, skip: Vec<bool>) -> crate::Result<Self> {
        if skip.is_empty()
            || skip.len() > head.rows
            || !head.rows.is_multiple_of(4)
            || skip.iter().all(|&v| v)
        {
            return Err("invalid active vocabulary".into());
        }
        let groups: Vec<_> = skip
            .chunks(4)
            .enumerate()
            .filter_map(|(i, g)| g.contains(&false).then_some(i))
            .collect();
        Ok(Self {
            scores: vec![f32::NEG_INFINITY; skip.len()],
            native: if head.supports_subset() {
                vec![]
            } else {
                vec![vec![0.; head.cols]; 16]
            },
            scratch: SubsetScratch::new(head.cols, 4 * groups.len()),
            groups,
            skip,
        })
    }
    pub fn project(&mut self, head: &Matrix, x: &[f32]) -> crate::Result<&[f32]> {
        if head.supports_subset() {
            head.project_subset(x, &self.groups, &mut self.scratch);
            for (&group, tile) in self
                .groups
                .iter()
                .zip(self.scratch.scores.as_chunks::<4>().0.iter())
            {
                for (i, &score) in (4 * group..self.skip.len()).zip(tile) {
                    if !self.skip[i] {
                        self.scores[i] = score;
                    }
                }
            }
        } else {
            let width = self.scores.len().div_ceil(self.native.len());
            self.scores
                .par_chunks_mut(width)
                .zip(&mut self.native)
                .enumerate()
                .for_each(|(block, (out, w))| {
                    for (i, y) in out.iter_mut().enumerate() {
                        let id = block * width + i;
                        if !self.skip[id] {
                            *y = head.native_single(id, w, x);
                        }
                    }
                });
        }
        if self
            .scores
            .iter()
            .zip(&self.skip)
            .any(|(v, &skip)| !skip && !v.is_finite())
        {
            return Err("nonfinite Nano draft logits".into());
        }
        Ok(&self.scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn protected() {
        for token in [
            "æ",
            "ø",
            "å",
            "Æ",
            "Ø",
            "Å",
            "rømmegrøt",
            "Nynorsk",
            "Hello",
            "fn() -> i32",
            "π",
            "Σ",
            "α",
            "β",
            "δ",
            "μ",
            "Ω",
            "σ",
            "γ",
            "≤",
            "≥",
            "→",
            "👩🏽‍🍳",
            "🍳",
            "°C",
            "½",
            "¼",
            "é",
            "ñ",
            "<0xFF>",
            "<中文>",
            "中A",
            "中2",
            "中!",
            "中🙂",
            "١٢",
            "─",
            "\t",
            "Đ",
            "Ǎ",
            "Ḁ",
            "a\u{0301}",
        ] {
            assert!(!classify(token.as_bytes(), false).skip(), "{token}");
        }
        for b in 0..=255 {
            assert!(!classify(&[b], false).skip())
        }
        assert!(!classify("中国".as_bytes(), true).skip());
    }
    #[test]
    fn pure_scripts() {
        for token in [
            "北京",
            "繁體",
            "العربية",
            "안녕하세요",
            "日本語かなカナ",
            "हिन्दी",
            "ไทย",
            "Москва",
            "עברית",
            "ܫܠܡܐ",
            "ދިވެހި",
            "ລາວ",
            "བོད",
            "မြန်မာ",
            "ქართული",
            "Հայերեն",
        ] {
            assert!(classify(token.as_bytes(), false).skip(), "{token}");
        }
    }
}

#[cfg(test)]
mod scoring {
    use super::*;
    use crate::weights::{bench_decay, bench_matrix, Buffers, MatrixPolicy};
    use std::{hint::black_box, time::Instant};

    fn matrix(format: &str, rows: usize, cols: usize) -> Matrix {
        match format {
            "Q8" => bench_matrix(rows, cols),
            "BF16" => {
                let mut head = bench_decay(rows, cols);
                for (i, pair) in head.data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    pair[0] = i.wrapping_mul(73).rotate_right(5) as u8;
                    pair[1] = if i % 13 < 6 { 0xbb } else { 0x3b };
                }
                head
            }
            _ => {
                let mut head = bench_decay(0, cols);
                head.rows = rows;
                head.policy = MatrixPolicy::Q5Had;
                head.data.resize(rows * cols / 32 * crate::q5::BYTES, 0);
                for (i, tile) in head
                    .data
                    .as_chunks_mut::<{ 4 * crate::q5::BYTES }>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    tile[..8].copy_from_slice(&[0, 32, 0, 32, 0, 32, 0, 32]);
                    tile[8..].fill((i.wrapping_mul(131) >> 5) as u8);
                }
                head
            }
        }
    }
    fn compare(head: &Matrix, skip: Vec<bool>, bench: bool) {
        let x = vec![(0..head.cols)
            .map(|i| (i % 113) as f32 / 113. - 0.5)
            .collect()];
        let mut active = ActiveHead::new(head, skip).unwrap();
        let mut buffers = Buffers::default();
        let mut full = || {
            head.project(&crate::q8::Shared::new(&x), head.rows, &mut buffers)
                .pop()
                .unwrap()
        };
        let expected = full();
        let actual = active.project(head, &x[0]).unwrap().to_vec();
        for (i, &score) in actual.iter().enumerate() {
            let want = if active.skip[i] {
                f32::NEG_INFINITY
            } else {
                expected[i]
            };
            assert_eq!(score.to_bits(), want.to_bits(), "row {i}");
        }
        if !bench {
            return;
        }
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..11 {
            for j in 0..2 {
                let k = (round + j) % 2;
                let start = Instant::now();
                if k == 0 {
                    let row = head
                        .project(&crate::q8::Shared::new(&x), head.rows, &mut buffers)
                        .pop()
                        .unwrap();
                    black_box(&row);
                    buffers.recycle(row);
                } else {
                    black_box(active.project(head, &x[0]).unwrap());
                }
                times[k].push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        let [full, trim] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[5]
        });
        println!(
            "skipped={} full={full:.4}ms active={trim:.4}ms speedup={:.4}x",
            active.skip.iter().filter(|&&x| x).count(),
            full / trim
        );
    }
    #[test]
    fn bit_identical_mixed_tiles_and_partial_prefix() {
        for format in ["Q5", "Q8", "BF16"] {
            compare(
                &matrix(format, 64, 256),
                (0..61)
                    .map(|i| i % 3 == 0 || (12..24).contains(&i))
                    .collect(),
                false,
            )
        }
    }
    #[test]
    #[ignore = "single-core full-size synthetic LM heads"]
    fn bench_latin_head() {
        let rows = 262144;
        for format in ["Q5", "Q8", "BF16"] {
            let head = matrix(format, rows, 3072);
            for percent in [35, 45] {
                print!("{format} {percent}% ");
                compare(
                    &head,
                    (0..rows)
                        .map(|i| i >= rows - rows * percent / 100)
                        .collect(),
                    true,
                )
            }
        }
    }
}
