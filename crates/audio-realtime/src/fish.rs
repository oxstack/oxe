//! Pinned S2-Pro speech assets. Plain user text cannot inject special tokens.
use crate::{
    dac::Dac,
    s2::{Depth, Model},
};
use sched::Pool;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::{self, Read},
    path::Path,
};
use unicode_normalization::UnicodeNormalization;

pub(crate) fn pinned(path: &Path, size: usize, sha: &str) -> io::Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    if file.metadata()?.len() != size as u64 {
        return Err(io::Error::other("wrong Fish asset length"));
    }
    let mut data = vec![0; size];
    file.take(size as u64).read_exact(&mut data)?;
    if format!("{:x}", Sha256::digest(&data)) != sha {
        return Err(io::Error::other("Fish asset digest mismatch"));
    }
    Ok(data)
}

struct Tokenizer {
    split: fancy_regex::Regex,
    bytes: [usize; 256],
    merges: HashMap<(usize, usize), (usize, usize)>,
}
impl Tokenizer {
    fn open(root: &Path) -> io::Result<Self> {
        let data = pinned(
            &root.join("tokenizer.json"),
            12217872,
            "f24e08099d45a8adf3f52f5f0b03276e433bb9d689bb15fcbcc48ce58744588b",
        )?;
        let j: serde_json::Value = serde_json::from_slice(&data)?;
        let split = fancy_regex::Regex::new(
            j["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
                .as_str()
                .unwrap(),
        )
        .map_err(io::Error::other)?;
        let id = |s: &str| j["model"]["vocab"][s].as_u64().unwrap() as usize;
        let mut extra = 256;
        let bytes = std::array::from_fn(|i| {
            let n = match i {
                33..=126 | 161..=172 | 174..=255 => i as u32,
                _ => {
                    extra += 1;
                    extra - 1
                }
            };
            id(&char::from_u32(n).unwrap().to_string())
        });
        let merges = j["model"]["merges"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(rank, m)| {
                let (a, b) = (m[0].as_str().unwrap(), m[1].as_str().unwrap());
                ((id(a), id(b)), (rank, id(&format!("{a}{b}"))))
            })
            .collect();
        Ok(Self {
            split,
            bytes,
            merges,
        })
    }
    fn prompt(&self, text: &str) -> io::Result<Vec<usize>> {
        crate::validate(text).map_err(io::Error::other)?;
        let mut ids = vec![
            151644, 8948, 198, 14166, 279, 3897, 1467, 311, 8806, 151645, 198, 151644, 872, 198,
        ];
        for piece in self.split.find_iter(&text.nfc().collect::<String>()) {
            let mut v: Vec<_> = piece
                .map_err(io::Error::other)?
                .as_str()
                .bytes()
                .map(|b| self.bytes[b as usize])
                .collect();
            while let Some((i, (_, id))) = v
                .windows(2)
                .enumerate()
                .filter_map(|(i, p)| self.merges.get(&(p[0], p[1])).map(|&r| (i, r)))
                .min_by_key(|(_, (rank, _))| *rank)
            {
                v[i] = id;
                v.remove(i + 1);
            }
            ids.extend(v);
        }
        ids.extend([151645, 198, 151644, 77091, 198, 151673]);
        Ok(ids)
    }
}

pub struct Speech {
    model: Model,
    dac: Dac,
    tokenizer: Tokenizer,
}
impl Speech {
    /// Call only after memory admission. Load the codec first so archive
    /// validation scratch is released before allocating the language model.
    pub fn open(root: &Path) -> io::Result<Self> {
        Ok(Self {
            tokenizer: Tokenizer::open(root)?,
            dac: Dac::open(root)?,
            model: Model::for_speech(root)?,
        })
    }
    pub fn generate(
        &self,
        pool: &Pool,
        text: &str,
        mut emit: impl FnMut(Vec<u8>) -> bool,
    ) -> io::Result<()> {
        let ids = self.tokenizer.prompt(text)?;
        let mut state = Default::default();
        // 44.1 -> 24 kHz is 80/147. Retain 24 samples of filter delay
        // across native hops and roll off above the output Nyquist limit.
        let taps: Vec<_> = (0..80)
            .map(|i| crate::listener::resampler(i as f32 / 80., 0.5))
            .collect();
        let mut history = [0.; 49];
        let mut phase = 0;
        let mut finite = true;
        self.model
            .generate(pool, &ids, crate::MAX_FRAMES, Depth::Paired, |codes| {
                let pcm = self.dac.frame(pool, &mut state, codes);
                let mut chunk = Vec::with_capacity(2230);
                for sample in pcm {
                    if !sample.is_finite() {
                        finite = false;
                        return false;
                    }
                    history.rotate_left(1);
                    history[48] = sample;
                    phase += 80;
                    if phase >= 147 {
                        phase -= 147;
                        let sample = history
                            .iter()
                            .zip(taps[phase])
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                        chunk.extend(((sample * 32767.).round() as i16).to_le_bytes());
                    }
                }
                emit(chunk)
            })?;
        if !finite {
            return Err(io::Error::other("nonfinite DAC output"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "run the release test binary in a pinned Fish asset directory"]
    fn learned_tokenizer() {
        let tokenizer = Tokenizer::open(Path::new(".")).unwrap();
        let hello = tokenizer.prompt("Hello world!").unwrap();
        assert_eq!(
            &hello[14..],
            &[9707, 1879, 0, 151645, 198, 151644, 77091, 198, 151673]
        );
        assert_eq!(
            tokenizer.prompt("e\u{301}").unwrap(),
            tokenizer.prompt("é").unwrap()
        );
        assert!(!tokenizer
            .prompt("<|semantic:0|>")
            .unwrap()
            .contains(&151678));
    }
}
