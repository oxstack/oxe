//! Conservative decoded-piece classification for opt-in CPU output heads.
use crate::{attr, Tokenizer};
use icu_properties::{
    props::{GeneralCategory, GeneralCategoryGroup, Script},
    CodePointMapData,
};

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
            let special = tok.token_attr(id) == attr::UNDEFINED
                || tok.token_attr(id)
                    & (attr::CONTROL
                        | attr::USER_DEFINED
                        | attr::UNKNOWN
                        | attr::UNUSED
                        | attr::BYTE)
                    != 0
                || [tok.bos, tok.eos, tok.eot, tok.pad, tok.unk].contains(&Some(id))
                || tok.is_eog(id);
            classify(&tok.piece(id, true), special)
        })
        .collect()
}

/// Strictly increasing original IDs. Padding has no ID and never participates in sampling.
#[derive(Debug, PartialEq, Eq)]
pub struct CompactVocab {
    kept_ids: Vec<u32>,
    vocab: usize,
}
impl CompactVocab {
    pub fn new(classes: &[Class]) -> Result<Self, String> {
        u32::try_from(classes.len()).map_err(|_| "vocabulary too large")?;
        let kept_ids: Vec<_> = classes
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (!c.skip()).then_some(i as u32))
            .collect();
        if kept_ids.is_empty() {
            return Err("empty compact vocabulary".into());
        }
        Ok(Self {
            kept_ids,
            vocab: classes.len(),
        })
    }
    pub fn ids(&self) -> &[u32] {
        &self.kept_ids
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    pub fn prefix(&self, rows: usize) -> &[u32] {
        &self.kept_ids[..self.kept_ids.partition_point(|&id| (id as usize) < rows)]
    }
    /// Move towards lower addresses before any kernel-specific interleaving.
    pub fn compact(&self, data: &mut Vec<u8>) -> Result<(), String> {
        if !data.len().is_multiple_of(self.vocab) || !self.vocab.is_multiple_of(4) {
            return Err("invalid output matrix".into());
        }
        let stride = data.len() / self.vocab;
        for (dst, &id) in self.ids().iter().enumerate() {
            let start = id as usize * stride;
            data.copy_within(start..start + stride, dst * stride);
        }
        data.truncate(self.ids().len().next_multiple_of(4) * stride);
        data[self.ids().len() * stride..].fill(0);
        data.shrink_to_fit();
        Ok(())
    }
    /// Reverse traversal preserves unread scores even when source and destination overlap.
    pub fn scatter(&self, row: &mut Vec<f32>, rows: usize) {
        let ids = self.prefix(rows);
        assert!(rows <= self.vocab && row.len() >= ids.len());
        row.reserve_exact(rows.saturating_sub(row.len()));
        row.resize(rows, f32::NEG_INFINITY);
        let mut end = rows;
        for (i, &id) in ids.iter().enumerate().rev() {
            let id = id as usize;
            row[id] = row[i];
            row[id + 1..end].fill(f32::NEG_INFINITY);
            end = id;
        }
        row[..end].fill(f32::NEG_INFINITY);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn qwen_gguf_attributes_and_partial_prefix() {
        use crate::gguf_meta::Meta::{Array, Int, Str};
        let pieces = [
            "北京",
            "مصر",
            "Россия",
            "ไทย",
            "서울",
            "<0xFF>",
            "你好",
            "æøåÆØÅ",
            "return",
            "京都",
            "π",
            "🙂",
        ];
        let table = crate::unicode::byte_to_cpt_table();
        let tokens = pieces
            .iter()
            .map(|s| Str(s.bytes().map(|b| table[b as usize]).collect()))
            .collect();
        let md = [
            ("tokenizer.ggml.model".into(), Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Str("qwen4".into())),
            ("tokenizer.ggml.merges".into(), Array(vec![])),
            ("tokenizer.ggml.tokens".into(), Array(tokens)),
            (
                "tokenizer.ggml.token_type".into(),
                Array(
                    [1, 2, 3, 4, 5, 6, 1, 1, 1, 1, 1, 1]
                        .into_iter()
                        .map(Int)
                        .collect(),
                ),
            ),
            ("tokenizer.ggml.eos_token_id".into(), Int(6)),
        ]
        .into_iter()
        .collect();
        let tok = Tokenizer::from_metadata(&md).unwrap();
        let map = CompactVocab::new(&classes(&tok)).unwrap();
        assert_eq!(map.ids(), &[1, 2, 3, 4, 5, 6, 7, 8, 10, 11]);
        let mut row = vec![1., 2., 3., 4., 5., 6., 7., 8., 10., 11., 0., 0.];
        map.scatter(&mut row, 11);
        assert_eq!(
            row,
            [
                f32::NEG_INFINITY,
                1.,
                2.,
                3.,
                4.,
                5.,
                6.,
                7.,
                8.,
                f32::NEG_INFINITY,
                10.
            ]
        );
    }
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
