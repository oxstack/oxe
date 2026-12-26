use super::*;
use fitq::state::{Layout, Transfer};
use half::f16;

impl NemoFitq {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn state_layout(&self) -> Layout {
        let s = self.shape;
        let row = 2 * (2 * crate::tq4::words_for_dim(s.att) + crate::tq4::words_for_dim(s.idx));
        let mut layout = Layout::default();
        for (b, _) in &self.layers {
            match b.mixer {
                Mixer::Gdp => {
                    layout.fixed += 1 + 4 * s.heads * (3 * (4 * s.dk + 3 * s.dv) + s.dk * s.dv)
                }
                Mixer::Dsa => layout.row += row,
            }
        }
        if self.has_mtp() {
            layout.fixed += 4 * s.d;
            layout.shifted = row;
        }
        if let Some(d) = &self.companion {
            layout.row += d.row_bytes();
        }
        layout
    }

    pub fn transfer_state(&mut self, mut io: Transfer<'_>, n: usize) -> Result<()> {
        if self.qfloat || n > self.context || (!io.loading() && self.position != n) {
            return Err(invalid());
        }
        io.begin(self.state_layout().bytes(n))?;
        if io.loading() {
            self.journal = None;
        }
        if let Some(d) = &mut self.companion {
            d.transfer(&mut io, n)?;
        }
        if n == 0 {
            self.reset();
            return Ok(());
        }
        let s = self.shape;
        for (b, l) in &mut self.layers {
            match b.mixer {
                Mixer::Gdp => {
                    let g = &mut l.gdp;
                    let mut offset = [g.oldest as u8];
                    io.bytes(&mut offset)?;
                    if offset[0] >= 3 {
                        return Err(invalid());
                    }
                    g.oldest = usize::from(offset[0]);
                    if io.loading() {
                        g.conv.resize(3 * s.heads * (4 * s.dk + 3 * s.dv), 0.);
                        g.state.resize(s.heads * s.dk * s.dv, 0.);
                    }
                    io.floats(&mut g.conv)?;
                    io.floats(&mut g.state)?;
                }
                Mixer::Dsa => transfer_kv(&mut io, &mut l.kv, s, n)?,
            }
        }
        if let Some(l) = &mut self.mtp {
            transfer_kv(&mut io, &mut l.kv, s, n - 1)?;
            if io.loading() {
                self.previous.get_or_insert_default().resize(s.d, 0.);
            }
            io.floats(self.previous.as_mut().ok_or_else(invalid)?)?;
        }
        self.position = n;
        Ok(())
    }
}
fn transfer_kv(io: &mut Transfer<'_>, kv: &mut Kv, s: Shape, n: usize) -> Result<()> {
    if io.loading() {
        kv.rows.resize(n * 2 * kv.words(s.att), f16::ZERO);
        kv.index.resize(n * kv.index_words(s.idx), f16::ZERO);
    }
    io.halves(&mut kv.rows)?;
    io.halves(&mut kv.index)
}
