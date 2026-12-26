//! Copy only committed causal state. A new speculative journal is armed by
//! the next verify, so scratch, discarded suffixes and model data stay local.
use super::*;
use fitq::state::{Layout, Transfer};

impl FitqQwen4Engine<'_> {
    pub fn state_layout(&self) -> Layout {
        let mut layout = Layout {
            fixed: 8
                + 4 * (self.ple.conv.history.len() + 4 * self.s.d)
                + usize::from(self.copy.is_some()),
            ..Default::default()
        };
        for l in self.layers.iter().chain(self.mtp.iter().map(|m| &m.layer)) {
            match &l.attention {
                Attention::Qsa(_) => {
                    layout.row += 416 * self.s.kv;
                    layout.pooled += 256;
                    layout.fixed += 512;
                }
                Attention::Gdn(g) => layout.fixed += 4 * (g.state.len() + g.conv.history.len()),
            }
        }
        if let Some(d) = &self.companion {
            layout.row += d.row_bytes();
        }
        layout
    }

    pub fn transfer_state(
        &mut self,
        mut io: Transfer<'_>,
        tokens: &[u32],
        exec: &Executor<'_, '_>,
    ) -> Result<()> {
        let n = tokens.len();
        let backend = self.backend(exec);
        if n > self.capacity
            || tokens.iter().any(|&id| id as usize >= self.s.vocab)
            || !matches!(
                backend,
                PrefillIdentity::OryonA8_128 | PrefillIdentity::HexagonA8_128
            )
            || (!io.loading()
                && (self.broken || self.pos != n || (n > 0 && self.identity != Some(backend))))
        {
            return Err(invalid());
        }
        io.begin(self.state_layout().bytes(n))?;
        if io.loading() {
            self.reset();
            if n > 0 {
                self.broken = true;
                self.last.resize(4 * self.s.d, 0.);
            }
        }
        if let Some(d) = &mut self.companion {
            d.transfer(&mut io, n)?;
        }
        if n == 0 {
            return Ok(());
        }
        for l in self
            .layers
            .iter_mut()
            .chain(self.mtp.iter_mut().map(|m| &mut m.layer))
        {
            match &mut l.attention {
                Attention::Qsa(q) => q.transfer(&mut io, n)?,
                Attention::Gdn(g) => {
                    io.floats(&mut g.state)?;
                    io.floats(&mut g.conv.history)?;
                }
            }
        }
        io.floats(&mut self.ple.conv.history)?;
        io.bytes(bytemuck::cast_slice_mut(&mut self.ple.prev))?;
        io.floats(&mut self.last)?;
        if let Some(copy) = &mut self.copy {
            copy.transfer(&mut io, tokens)?;
        }
        if io.loading() {
            self.trunk_input.clear();
            self.identity = Some(backend);
            self.pos = n;
            self.broken = false;
        }
        Ok(())
    }
}
