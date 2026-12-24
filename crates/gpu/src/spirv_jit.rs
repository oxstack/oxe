//! Direct SPIR-V 1.6 compute emitter. IDs below 53 are the fixed module ABI.
//! All offsets inside the scratch arena count binary32 elements.
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
type Id = u32;
pub(super) const COMPACT: u32 = 100;
pub(super) const EIGHT: u32 = 102;
pub(super) const TRIPLES: u32 = 103;
pub(super) const VECTOR: u32 = 101;
const U: Id = 2;
const F: Id = 3;
const BOOL: Id = 4;
const INPUT_VIEW: Id = 52;
const COUNTER_VIEW: Id = 48;
const W: Id = 20;
const UP: Id = 21;
const DATA: Id = 22;
const KV: Id = 23;
pub(super) const VERIFY: u32 = 64;
pub(super) const BATCH: u32 = 512;
pub(super) const CTX: u32 = if cfg!(feature = "jit-4k") { 4096 } else { 2560 };
pub(super) const IDS: u32 = 0;
pub(super) const DECODE_SUBGROUPS: u32 = 4;
pub(super) const X: u32 = CTX;
pub(super) const Y: u32 = X + 3072 * BATCH;
pub(super) const Q: u32 = Y + 3072 * BATCH;
pub(super) const K: u32 = Q + 6144 * BATCH;
pub(super) const V: u32 = K + 1024 * BATCH;
pub(super) const G: u32 = V + 1024 * BATCH;
pub(super) const A: u32 = G + 4096 * BATCH;
pub(super) const R: u32 = A + 6144 * BATCH;
// The attention output projection consumes A before the FFN gate/up
// dispatch. Its barrier retires all attention readers before H reuses
// their scratch. Keep X, Y, R and the router live across the FFN.
pub(super) const H: u32 = R - 10752 * BATCH;
const _: () = assert!(H >= Q && H != K && H != V && H != G && H != A);
pub(super) const SCORES: u32 = R + 3072 * BATCH;
pub(super) const PICKS: u32 = SCORES + 160 * BATCH;
// At most one partially occupied tile per expert.
const COUNTS: u32 = PICKS + 32 * BATCH;
// Dense Nanbeige has no expert router. Its unused counters precede
// the optional tap arena and are disjoint from winner output at X.
pub(super) const REPLAY_POSITION: u32 = COUNTS;
const STARTS: u32 = COUNTS + 160;
const TILES: u32 = STARTS + 161;
const RANKS: u32 = TILES + 160 + BATCH * 2;
const GROUP_ROWS: u32 = 16 * BATCH + 160 * 32;
pub(super) const GATHER: u32 = RANKS + 16 * BATCH;
// Down overwrites the gathered inputs only after gate/up completes.
pub(super) const MIX: u32 = GATHER;
pub(super) const PANEL: u32 = MIX + 2048 * GROUP_ROWS;
pub(super) const LOGITS: u32 = PANEL + 512 * GROUP_ROWS;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Op {
    Embed(u32, u32),
    Tap(u32, u32),
    Checkpoint {
        restore: bool,
    },
    Quant {
        src: u32,
        d: u32,
        block: u32,
    },
    Mat {
        fmt: u32,
        k: u32,
        n: u32,
        src: u32,
        dst: u32,
        pair: bool,
        tile: u32,
        cooperative: bool,
    },
    Norm {
        d: u32,
        eps: u32,
        add: bool,
        dst: u32,
        moe: bool,
        grouped: bool,
        tap: Option<(u32, u32)>,
    },
    Rope {
        heads: u32,
        kv: u32,
        base: u32,
        neox: bool,
    },
    Flash {
        heads: u32,
        kv: u32,
        gated: bool,
    },
    Attend {
        heads: u32,
        kv: u32,
        gated: bool,
    },
    Pack8(u32),
    Pack16(u32, u32),
    Capture(u32, u32, u32),
    Winners,
    Clear,
    Bucket(u32),
    Gather,
    Route(u32, bool),
}
impl Op {
    // Only these passes in the dense greedy graph depend on the
    // absolute position. Keep all other pipelines shared across widths.
    pub(super) fn replay_position(self) -> bool {
        matches!(
            self,
            Self::Embed(..) | Self::Quant { .. } | Self::Rope { .. } | Self::Attend { .. }
        )
    }
}

// Core instruction numbers from the SPIR-V binary grammar. Keep them
// distinct from result IDs and GLSL.std.450 extended instruction numbers.
#[repr(u32)]
enum Spv {
    Extension = 10,
    TypeArray = 28,
    ConstantComposite = 44,
    AtomicIAdd = 234,
    GroupNonUniformIAdd = 349,
    ControlBarrier = 224,
    TypeMatrix = 4456,
    MatrixLoad = 4457,
    MatrixStore = 4458,
    MatrixMulAdd = 4459,
    ExtInstImport = 11,
    ExtInst = 12,
    MemoryModel = 14,
    EntryPoint = 15,
    ExecutionMode = 16,
    Capability = 17,
    TypeVoid = 19,
    TypeBool = 20,
    TypeInt = 21,
    TypeFloat = 22,
    TypeVector = 23,
    TypeRuntimeArray = 29,
    TypeStruct = 30,
    TypePointer = 32,
    TypeFunction = 33,
    Constant = 43,
    Function = 54,
    FunctionEnd = 56,
    Variable = 59,
    Load = 61,
    Store = 62,
    AccessChain = 65,
    Decorate = 71,
    MemberDecorate = 72,
    VectorExtractDynamic = 77,
    CompositeExtract = 81,
    CopyObject = 83,
    CompositeConstruct = 80,
    ConvertFToS = 110,
    ConvertFToU = 109,
    ConvertSToF = 111,
    ConvertUToF = 112,
    FConvert = 115,
    Bitcast = 124,
    QuantizeToF16 = 116,
    FNegate = 127,
    IAdd = 128,
    FAdd = 129,
    FSub = 131,
    IMul = 132,
    FMul = 133,
    UDiv = 134,
    FDiv = 136,
    UMod = 137,
    Select = 169,
    IEqual = 170,
    ULessThan = 176,
    FOrdEqual = 180,
    BitwiseXor = 198,
    BitFieldSExtract = 202,
    BitFieldUExtract = 203,
    Phi = 245,
    LoopMerge = 246,
    SelectionMerge = 247,
    Label = 248,
    Branch = 249,
    BranchConditional = 250,
    Return = 253,
    GroupNonUniformFAdd = 350,
    GroupNonUniformUMin = 354,
    GroupNonUniformFMax = 358,
}

fn inst(dst: &mut Vec<u32>, op: Spv, args: &[u32]) {
    dst.push(((args.len() as u32 + 1) << 16) | op as u32);
    dst.extend_from_slice(args);
}
struct Shader {
    decode_rows: u32,
    narrow: bool,
    replay: bool,
    fp16_kv: bool,
    fp16_prompt: bool,
    width: u32,
    next: Cell<Id>,
    constants: RefCell<HashMap<(Id, u32), Id>>,
    body: RefCell<Vec<u32>>,
    block: Cell<Id>,
    loop_control: u32,
}
impl Shader {
    fn id(&self) -> Id {
        self.next.replace(self.next.get() + 1)
    }
    fn emit(&self, op: Spv, a: &[Id]) {
        inst(&mut self.body.borrow_mut(), op, a)
    }
    fn val(&self, op: Spv, t: Id, a: &[Id]) -> Id {
        let id = self.id();
        let mut b = self.body.borrow_mut();
        b.extend_from_slice(&[((a.len() as u32 + 3) << 16) | op as u32, t, id]);
        b.extend_from_slice(a);
        id
    }
    fn constant(&self, t: Id, x: u32) -> Id {
        *self
            .constants
            .borrow_mut()
            .entry((t, x))
            .or_insert_with(|| self.id())
    }
    fn u(&self, x: u32) -> Id {
        self.constant(U, x)
    }
    fn f(&self, x: f32) -> Id {
        self.constant(F, x.to_bits())
    }
    fn add(&self, x: Id, y: Id) -> Id {
        self.val(Spv::IAdd, U, &[x, y])
    }
    fn plus(&self, x: Id, y: u32) -> Id {
        self.add(x, self.u(y))
    }
    fn times(&self, x: Id, y: u32) -> Id {
        self.val(Spv::IMul, U, &[x, self.u(y)])
    }
    fn div(&self, x: Id, y: u32) -> Id {
        self.val(Spv::UDiv, U, &[x, self.u(y)])
    }
    fn rem(&self, x: Id, y: u32) -> Id {
        self.val(Spv::UMod, U, &[x, self.u(y)])
    }
    fn bits(&self, x: Id, start: Id, n: u32) -> Id {
        self.val(Spv::BitFieldUExtract, U, &[x, start, self.u(n)])
    }
    fn float(&self, x: Id) -> Id {
        self.val(Spv::ConvertUToF, F, &[x])
    }
    fn sum(&self, x: Id, y: Id) -> Id {
        self.val(Spv::FAdd, F, &[x, y])
    }
    fn mul(&self, x: Id, y: Id) -> Id {
        self.val(Spv::FMul, F, &[x, y])
    }
    fn sub(&self, x: Id, y: Id) -> Id {
        self.val(Spv::FSub, F, &[x, y])
    }
    fn ratio(&self, x: Id, y: Id) -> Id {
        self.val(Spv::FDiv, F, &[x, y])
    }
    fn ext(&self, op: u32, x: Id) -> Id {
        self.val(Spv::ExtInst, F, &[1, op, x])
    }
    fn sigmoid(&self, x: Id) -> Id {
        self.ratio(
            self.f(1.),
            self.sum(self.f(1.), self.ext(27, self.val(Spv::FNegate, F, &[x]))),
        )
    }
    fn reduce(&self, x: Id) -> Id {
        self.val(Spv::GroupNonUniformFAdd, F, &[self.u(3), 0, x])
    }
    fn ptr(&self, b: Id, i: Id) -> Id {
        self.val(
            Spv::AccessChain,
            if b < DATA || b == COUNTER_VIEW {
                12
            } else {
                13
            },
            &[b, self.u(0), i],
        )
    }
    fn read(&self, b: Id, i: Id) -> Id {
        self.val(
            Spv::Load,
            if b < DATA || b == COUNTER_VIEW { U } else { F },
            &[self.ptr(b, i)],
        )
    }
    fn get(&self, base: u32, i: Id) -> Id {
        self.read(DATA, self.plus(i, base))
    }
    fn put(&self, base: u32, i: Id, v: Id) {
        self.emit(Spv::Store, &[self.ptr(DATA, self.plus(i, base)), v])
    }
    fn push(&self, i: u32) -> Id {
        if self.replay && i == 0 {
            return self.index(REPLAY_POSITION, self.u(0));
        }
        self.val(
            Spv::Load,
            U,
            &[self.val(Spv::AccessChain, 16, &[24, self.u(i)])],
        )
    }
    fn label(&self, id: Id) {
        self.emit(Spv::Label, &[id]);
        self.block.set(id);
    }
    fn leader(&self, lane: Id, body: impl FnOnce()) {
        self.when(self.val(Spv::IEqual, BOOL, &[lane, self.u(0)]), body);
    }
    fn when(&self, first: Id, body: impl FnOnce()) {
        let yes = self.id();
        let end = self.id();
        self.emit(Spv::SelectionMerge, &[end, 0]);
        self.emit(Spv::BranchConditional, &[first, yes, end]);
        self.label(yes);
        body();
        self.emit(Spv::Branch, &[end]);
        self.label(end);
    }
    // Structured counted loop with SSA induction variable and float accumulators.
    fn fold(&self, end: Id, initial: &[Id], body: impl FnOnce(Id, &[Id]) -> Vec<Id>) -> Vec<Id> {
        self.fold_typed(F, end, initial, body)
    }
    fn fold_typed(
        &self,
        ty: Id,
        end: Id,
        initial: &[Id],
        body: impl FnOnce(Id, &[Id]) -> Vec<Id>,
    ) -> Vec<Id> {
        let entry = self.block.get();
        let [head, work, cont, exit, i, next] = std::array::from_fn(|_| self.id());
        self.emit(Spv::Branch, &[head]);
        self.label(head);
        self.emit(Spv::Phi, &[U, i, self.u(0), entry, next, cont]);
        let back: Vec<_> = initial.iter().map(|_| self.id()).collect();
        let acc: Vec<_> = initial
            .iter()
            .zip(&back)
            .map(|(&a, &b)| self.val(Spv::Phi, ty, &[a, entry, b, cont]))
            .collect();
        let test = self.val(Spv::ULessThan, BOOL, &[i, end]);
        self.emit(Spv::LoopMerge, &[exit, cont, self.loop_control]);
        self.emit(Spv::BranchConditional, &[test, work, exit]);
        self.label(work);
        let out = body(i, &acc);
        assert_eq!(out.len(), acc.len());
        self.emit(Spv::Branch, &[cont]);
        self.label(cont);
        for (v, id) in out.into_iter().zip(back) {
            self.emit(Spv::CopyObject, &[ty, id, v]);
        }
        self.emit(Spv::IAdd, &[U, next, i, self.u(1)]);
        self.emit(Spv::Branch, &[head]);
        self.label(exit);
        acc
    }
    fn octet(&self, b: Id, p: Id) -> Id {
        self.bits(
            self.read(b, self.div(p, 4)),
            self.times(self.rem(p, 4), 8),
            8,
        )
    }
    fn signed(&self, x: Id) -> Id {
        self.sub(
            self.float(self.val(Spv::BitwiseXor, U, &[x, self.u(128)])),
            self.f(128.),
        )
    }
    // Logical addresses stay in scalar units even when a word holds two halves.
    fn cache(&self, i: Id) -> Id {
        let x = self.read(KV, if self.fp16_kv { self.div(i, 2) } else { i });
        if !self.fp16_kv {
            return x;
        }
        let h = self.val(Spv::ExtInst, 6, &[1, 62, self.val(Spv::Bitcast, U, &[x])]);
        self.val(Spv::VectorExtractDynamic, F, &[h, self.rem(i, 2)])
    }
    fn half(&self, b: Id, p: Id) -> Id {
        let h = self.val(Spv::ExtInst, 6, &[1, 62, self.read(b, self.div(p, 4))]);
        self.val(
            Spv::VectorExtractDynamic,
            F,
            &[h, self.rem(self.div(p, 2), 2)],
        )
    }
    // Each lane walks one byte position across consecutive 32-element groups.
    fn weight(&self, b: Id, fmt: u32, i: Id) -> Id {
        if fmt == 0 {
            return self.val(Spv::Bitcast, F, &[self.read(b, i)]);
        }
        let lane = self.rem(i, 32);
        if fmt == 8 {
            let p = self.times(self.div(i, 32), 34);
            return self.mul(
                self.half(b, p),
                self.signed(self.octet(b, self.add(self.plus(p, 2), lane))),
            );
        }
        let j = self.rem(i, 256);
        let g = self.div(j, 32);
        if fmt == 14 {
            let p = self.times(self.div(i, 256), 210);
            let half = self.div(j, 128);
            let lo = self.octet(
                b,
                self.add(self.add(p, self.times(half, 64)), self.rem(j, 64)),
            );
            let hi = self.octet(
                b,
                self.add(self.plus(p, 128), self.add(self.times(half, 32), lane)),
            );
            let q = self.add(
                self.bits(lo, self.times(self.rem(self.div(g, 2), 2), 4), 4),
                self.times(self.bits(hi, self.times(self.rem(g, 4), 2), 2), 16),
            );
            let scale = self.signed(self.octet(b, self.add(self.plus(p, 192), self.div(j, 16))));
            return self.mul(
                self.mul(self.half(b, self.plus(p, 208)), scale),
                self.sub(self.float(q), self.f(32.)),
            );
        }
        let p = self.times(self.div(i, 256), if fmt == COMPACT { 112 } else { 144 });
        let (scale, minimum) = self.q4_params(b, p, g);
        let q = if fmt == COMPACT {
            let word = self.add(self.div(p, 4), self.times(g, 3));
            let mut q = self.f(0.5);
            for j in 0..3 {
                let bit = self.bits(self.read(b, self.plus(word, 4 + j)), lane, 1);
                q = self.sum(q, self.mul(self.float(bit), self.f((2 << j) as f32)));
            }
            q
        } else {
            let packed = self.octet(
                b,
                self.add(
                    self.plus(p, 16),
                    self.add(self.times(self.div(g, 2), 32), lane),
                ),
            );
            self.float(self.bits(packed, self.times(self.rem(g, 2), 4), 4))
        };
        self.sub(self.mul(scale, q), minimum)
    }

    fn q4_params(&self, b: Id, p: Id, g: Id) -> (Id, Id) {
        let header = self.add(p, self.rem(g, 4));
        let c = self.octet(b, self.plus(header, 12));
        let param = |offset, shift| {
            let a = self.octet(b, self.plus(header, offset));
            let high = self.add(
                self.bits(c, self.u(shift), 4),
                self.times(self.div(a, 64), 16),
            );
            self.float(self.val(
                Spv::Select,
                U,
                &[
                    self.val(Spv::ULessThan, BOOL, &[g, self.u(4)]),
                    self.rem(a, 64),
                    high,
                ],
            ))
        };
        (
            self.mul(self.half(b, p), param(4, 0)),
            self.mul(self.half(b, self.plus(p, 2)), param(8, 4)),
        )
    }

    // Native GGUF strips are 16-aligned in K. Every lane shares one
    // scale across its strip, even at the half-block boundary of Q6_K.
    fn vector_weights(&self, b: Id, i: Id, fmt: u32) -> Vec<Id> {
        let buffer = if b == 37 { W } else { UP };
        if fmt == 12 {
            let p = self.times(self.div(i, 256), 144);
            let g = self.rem(self.div(i, 32), 8);
            let (scale, minimum) = self.q4_params(buffer, p, g);
            let offset = self.add(
                self.plus(p, 16),
                self.add(self.times(self.div(g, 2), 32), self.rem(i, 32)),
            );
            let ptr = self.val(Spv::AccessChain, 36, &[b, self.u(0), self.div(offset, 16)]);
            let vec = self.val(Spv::Load, 32, &[ptr]);
            let shift = self.times(self.rem(g, 2), 4);
            return (0..4)
                .flat_map(|j| {
                    let word = self.val(Spv::CompositeExtract, U, &[vec, j]);
                    (0..4).map(move |byte| {
                        let code = self.bits(word, self.plus(shift, byte * 8), 4);
                        self.sub(self.mul(scale, self.float(code)), minimum)
                    })
                })
                .collect();
        }
        if fmt == 14 {
            let p = self.times(self.div(i, 256), 210);
            let j = self.rem(i, 256);
            let half = self.div(j, 128);
            let lo = self.add(p, self.add(self.times(half, 64), self.rem(j, 64)));
            let hi = self.add(
                self.plus(p, 128),
                self.add(self.times(half, 32), self.rem(j, 32)),
            );
            let ls = self.times(self.rem(self.div(j, 64), 2), 4);
            let hs = self.times(self.rem(self.div(j, 32), 4), 2);
            let scale = self.mul(
                self.half(buffer, self.plus(p, 208)),
                self.signed(self.octet(buffer, self.add(self.plus(p, 192), self.div(j, 16)))),
            );
            return (0..16)
                .map(|t| {
                    let l = self.bits(self.octet(buffer, self.plus(lo, t)), ls, 4);
                    let h = self.bits(self.octet(buffer, self.plus(hi, t)), hs, 2);
                    let q = self.add(l, self.times(h, 16));
                    self.mul(scale, self.sub(self.float(q), self.f(32.)))
                })
                .collect();
        }
        let (scale, w) = self.vector_codes(b, i, fmt);
        w.into_iter().map(|v| self.mul(scale, v)).collect()
    }
    fn vector_codes(&self, b: Id, i: Id, fmt: u32) -> (Id, Vec<Id>) {
        if fmt == EIGHT {
            let base = self.times(self.div(i, 256), 272);
            let offset = self.add(base, self.plus(self.rem(i, 256), 16));
            let ptr = self.val(Spv::AccessChain, 36, &[b, self.u(0), self.div(offset, 16)]);
            let vec = self.val(Spv::Load, 32, &[ptr]);
            let scale = self.half(
                if b == 37 { W } else { UP },
                self.add(base, self.times(self.rem(self.div(i, 32), 8), 2)),
            );
            let words = [0, 1, 2, 3].map(|j| self.val(Spv::CompositeExtract, U, &[vec, j]));
            return (
                scale,
                (0..16)
                    .map(|j| {
                        let code = self.val(
                            Spv::BitFieldSExtract,
                            U,
                            &[words[j / 4], self.u((j as u32 % 4) * 8), self.u(8)],
                        );
                        self.val(Spv::ConvertSToF, F, &[code])
                    })
                    .collect(),
            );
        }

        let (factor, a, b, c, last) = if fmt == TRIPLES {
            let buffer = if b == 37 { W } else { UP };
            let base = self.times(self.div(i, 256), 212);
            let group = self.rem(self.div(i, 16), 16);
            let index = self.add(self.div(base, 4), self.times(group, 3));
            let [a, b, c] = [0, 1, 2].map(|v| self.read(buffer, self.plus(index, v)));
            let factor = self.mul(
                self.half(buffer, self.plus(base, 208)),
                self.signed(self.octet(buffer, self.plus(self.add(base, group), 192))),
            );
            let d = self.add(
                self.bits(a, self.u(30), 2),
                self.add(
                    self.times(self.bits(b, self.u(30), 2), 4),
                    self.times(self.bits(c, self.u(30), 2), 16),
                ),
            );
            (factor, a, b, c, d)
        } else {
            let ptr = self.val(Spv::AccessChain, 36, &[b, self.u(0), self.div(i, 16)]);
            let vec = self.val(Spv::Load, 32, &[ptr]);
            let [a, b, c, d] = [0, 1, 2, 3].map(|j| self.val(Spv::CompositeExtract, U, &[vec, j]));
            let h = self.val(Spv::ExtInst, 6, &[1, 62, d]);
            let factor = self.mul(
                self.val(Spv::CompositeExtract, F, &[h, 0]),
                self.signed(self.bits(d, self.u(16), 8)),
            );
            (factor, a, b, c, self.bits(d, self.u(24), 6))
        };
        (
            factor,
            (0..16)
                .map(|j| {
                    let (word, offset) = if j == 15 {
                        (last, 0)
                    } else {
                        ([a, b, c][j / 5], 6 * (j as u32 % 5))
                    };
                    let code =
                        self.val(Spv::BitFieldSExtract, U, &[word, self.u(offset), self.u(6)]);
                    self.val(Spv::ConvertSToF, F, &[code])
                })
                .collect(),
        )
    }
    // Reuse each 16-element activation strip across output channels.
    fn decode<const STRIPS: usize>(&self, op: Op, col: Id, row: Id, z: Id, lane: Id) {
        let Op::Mat {
            fmt,
            k,
            n,
            src,
            dst,
            pair,
            ..
        } = op
        else {
            unreachable!()
        };
        let channels = STRIPS as u32 / if pair { 2 } else { 1 };
        let col = self.times(col, channels);
        let col = if n > 65535 {
            self.add(self.times(z, n / 4), col)
        } else {
            col
        };
        let rows = self.decode_rows;
        let first = self.times(row, rows);
        let input = if dst == LOGITS {
            self.add(first, self.push(1))
        } else {
            first
        };
        let stride = self.width * 16;
        // The strip index, scale placement, dot order and reduction are
        // invariant in M. Load each strip once per K iteration.
        let sums = self.fold(
            self.u(k / stride),
            &vec![self.f(0.); STRIPS * rows as usize],
            |block, acc| {
                let c = self.add(self.times(block, stride), self.times(lane, 16));
                if self.narrow {
                    // M=1 uses 16 aligned floats per lane. Finish each dot
                    // before unpacking the next strip, including paired up.
                    let base = self.div(self.plus(self.add(self.times(input, k), c), src), 4);
                    let x = [0, 1, 2, 3].map(|j| {
                        let ptr = self.val(
                            Spv::AccessChain,
                            36,
                            &[INPUT_VIEW, self.u(0), self.plus(base, j)],
                        );
                        let v = self.val(Spv::Load, 32, &[ptr]);
                        [0, 1, 2, 3].map(|i| {
                            self.val(
                                Spv::Bitcast,
                                F,
                                &[self.val(Spv::CompositeExtract, U, &[v, i])],
                            )
                        })
                    });
                    return (0..STRIPS as u32)
                        .map(|j| {
                            let wi = self.add(self.times(self.plus(col, j % channels), k), c);
                            let (scale, w) = self.vector_codes(37 + j / channels, wi, fmt);
                            let dot = w
                                .into_iter()
                                .zip(x.into_iter().flatten())
                                .fold(self.f(0.), |sum, (v, a)| self.sum(sum, self.mul(v, a)));
                            self.sum(acc[j as usize], self.mul(dot, scale))
                        })
                        .collect();
                }
                let weights: [_; STRIPS] = std::array::from_fn(|j| {
                    let j = j as u32;
                    let wi = self.add(self.times(self.plus(col, j % channels), k), c);
                    self.vector_codes(37 + j / channels, wi, fmt)
                });
                let mut next = Vec::with_capacity(acc.len());
                for r in 0..rows {
                    let base = self.add(self.times(self.plus(input, r), k), c);
                    let x: [_; 16] =
                        std::array::from_fn(|j| self.get(src, self.plus(base, j as u32)));
                    for (scale, w) in &weights {
                        let dot = w
                            .iter()
                            .zip(x)
                            .fold(self.f(0.), |sum, (&v, a)| self.sum(sum, self.mul(v, a)));
                        next.push(self.sum(acc[next.len()], self.mul(dot, *scale)));
                    }
                }
                next
            },
        );
        let sums: Vec<_> = sums.into_iter().map(|v| self.reduce(v)).collect();
        self.leader(lane, || {
            for (r, values) in sums.as_chunks::<STRIPS>().0.iter().enumerate() {
                let base = self.times(self.plus(first, r as u32), n);
                for j in 0..channels {
                    let x = values[j as usize];
                    let y = if pair {
                        self.mul(
                            self.mul(x, self.sigmoid(x)),
                            values[j as usize + STRIPS / 2],
                        )
                    } else {
                        x
                    };
                    self.put(dst, self.add(base, self.plus(col, j)), y);
                }
            }
        });
    }
    // The shared row pitch is 36 floats, including four padding
    // elements to stagger adjacent columns across memory banks.
    // A single 32-lane subgroup expands one K strip of 16 weight
    // columns. All token rows reuse it. A is row-major, B transposed.
    fn cooperative(&self, op: Op, col: Id, row: Id, z: Id, lane: Id) {
        let Op::Mat {
            fmt,
            k,
            n,
            src,
            dst,
            pair,
            tile,
            ..
        } = op
        else {
            unreachable!()
        };
        let grouped = matches!(dst, PANEL | MIX);
        let weight_col = if grouped {
            let active = self.val(
                Spv::ULessThan,
                BOOL,
                &[row, self.index(STARTS + 160, self.u(0))],
            );
            let done = self.id();
            let work = self.id();
            self.emit(Spv::SelectionMerge, &[work, 0]);
            self.emit(Spv::BranchConditional, &[active, work, done]);
            self.label(done);
            self.emit(Spv::Return, &[]);
            self.label(work);
            self.add(self.times(self.index(TILES, row), n), col)
        } else if n > 65535 {
            self.add(self.times(z, n / 4), col)
        } else {
            col
        };
        let col = if grouped { col } else { weight_col };
        let first = self.times(row, tile);
        let shared = |i| self.val(Spv::AccessChain, 45, &[46, i]);
        let barrier = || self.emit(Spv::ControlBarrier, &[self.u(2), self.u(2), self.u(264)]);
        let groups = if pair { 2 } else { 1 };
        let count = tile / 8 * 2;
        let sums = self.fold_typed(
            42,
            self.u(k / 32),
            &vec![47; (count * groups) as usize],
            |block, acc| {
                let c = self.times(block, 32);
                let wi = self.add(
                    self.times(self.add(weight_col, self.div(lane, 2)), k),
                    self.add(c, self.times(self.rem(lane, 2), 16)),
                );
                let mut acc = acc.to_vec();
                for g in 0..groups {
                    let w = self.vector_weights(37 + g, wi, fmt);
                    barrier();
                    for (j, v) in w.into_iter().enumerate() {
                        self.emit(
                            Spv::Store,
                            &[
                                shared(self.plus(
                                    self.add(
                                        self.times(lane, 16),
                                        self.times(self.div(lane, 2), 4),
                                    ),
                                    j as u32,
                                )),
                                v,
                            ],
                        );
                    }
                    barrier();
                    for h in [0, 8, 16, 24] {
                        // Convert loaded register fragments, preserving the driver-defined lane mapping.
                        let convert = |id, x| {
                            if self.fp16_prompt {
                                self.val(Spv::FConvert, id, &[x])
                            } else {
                                x
                            }
                        };
                        let a: Vec<_> = (0..tile / 8)
                            .map(|m| {
                                let base = self.add(self.times(self.plus(first, m * 8), k), c);
                                self.val(
                                    Spv::MatrixLoad,
                                    40,
                                    &[
                                        self.ptr(DATA, self.plus(base, src + h)),
                                        self.u(0),
                                        self.u(k),
                                    ],
                                )
                            })
                            .map(|x| convert(50, x))
                            .collect();
                        for j in 0..2 {
                            let b = self.val(
                                Spv::MatrixLoad,
                                41,
                                &[shared(self.u(j * 288 + h)), self.u(1), self.u(36)],
                            );
                            let b = convert(51, b);
                            for (m, &x) in a.iter().enumerate() {
                                let slot = &mut acc[(g * count + j) as usize + m * 2];
                                *slot = self.val(Spv::MatrixMulAdd, 42, &[x, b, *slot]);
                            }
                        }
                    }
                }
                acc
            },
        );
        // A single projection already has the requested row-major layout.
        // Write fragments straight to the arena, bypassing the shared epilogue.
        if !pair {
            for (i, &sum) in sums.iter().enumerate() {
                let i = i as u32;
                let base = self.add(self.times(self.plus(first, i / 2 * 8), n), col);
                self.emit(
                    Spv::MatrixStore,
                    &[
                        self.ptr(DATA, self.plus(base, dst + i % 2 * 8)),
                        sum,
                        self.u(0),
                        self.u(n),
                    ],
                );
            }
            return;
        }
        barrier();
        for (i, &sum) in sums.iter().enumerate() {
            let i = i as u32;
            let offset = i % 2 * 8 + i % count / 2 * 8 * 16 + i / count * 512;
            self.emit(
                Spv::MatrixStore,
                &[shared(self.u(offset)), sum, self.u(0), self.u(16)],
            );
        }
        barrier();
        for t in 0..tile / 2 {
            let read = |base| self.val(Spv::Load, F, &[shared(self.plus(lane, base + t * 32))]);
            let x = read(0);
            let y = self.mul(self.mul(x, self.sigmoid(x)), read(512));
            self.put(
                dst,
                self.add(
                    self.times(self.add(self.plus(first, t * 2), self.div(lane, 16)), n),
                    self.add(col, self.rem(lane, 16)),
                ),
                y,
            );
        }
    }
    fn index(&self, base: u32, i: Id) -> Id {
        self.val(Spv::ConvertFToU, U, &[self.get(base, i)])
    }
    fn kernel(&self, op: Op) {
        let wg = self.val(Spv::Load, 5, &[25]);
        let [col, row, z] = [0, 1, 2].map(|i| self.val(Spv::CompositeExtract, U, &[wg, i]));
        let lane = self.val(Spv::Load, U, &[26]);
        let width = self.width;
        let pos = self.add(self.push(0), row);
        let linear = self.add(self.times(col, width), lane);
        match op {
            Op::Mat {
                tile: 1,
                fmt: VECTOR | TRIPLES | EIGHT,
                dst: Q | K | V | G | R | H | LOGITS,
                ..
            } => {
                if self.narrow {
                    let lane = self.val(Spv::Load, U, &[29]);
                    let col = self.add(
                        self.times(col, DECODE_SUBGROUPS),
                        self.val(Spv::Load, U, &[39]),
                    );
                    self.decode::<2>(op, col, row, z, lane)
                } else {
                    self.decode::<4>(op, col, row, z, lane)
                }
            }
            Op::Mat {
                cooperative: true, ..
            } => self.cooperative(op, self.times(col, 16), row, z, lane),
            Op::Quant { src, d, block } => {
                // Nanbeige diagnostic. Match the CPU block boundaries. Q8_K
                // has a signed scale, whose sign cancels on dequantization.
                let (buffer, base) = if matches!(src, K | V) {
                    let base = self.add(self.push(2), self.times(pos, d));
                    (
                        KV,
                        if src == V {
                            self.plus(base, CTX * d)
                        } else {
                            base
                        },
                    )
                } else {
                    (DATA, self.plus(self.times(row, d), src))
                };
                let first = self.add(self.add(base, self.times(col, block)), lane);
                let mut maximum = self.f(0.);
                let mut values = vec![];
                for j in (0..block).step_by(32) {
                    let p = self.ptr(buffer, self.plus(first, j));
                    let v = self.val(Spv::Load, F, &[p]);
                    maximum = self.val(Spv::ExtInst, F, &[1, 40, maximum, self.ext(4, v)]);
                    values.push((p, v));
                }
                let max = self.val(Spv::GroupNonUniformFMax, F, &[self.u(3), 0, maximum]);
                let nonzero = self.val(
                    Spv::Select,
                    F,
                    &[
                        self.val(Spv::FOrdEqual, BOOL, &[max, self.f(0.)]),
                        self.f(1.),
                        max,
                    ],
                );
                let (inv, scale) = if block == 32 {
                    let scale = self.ratio(nonzero, self.f(127.));
                    (
                        self.ratio(self.f(1.), scale),
                        self.val(Spv::QuantizeToF16, F, &[scale]),
                    )
                } else {
                    let inv = self.ratio(self.f(127.), nonzero);
                    (inv, self.ratio(self.f(1.), inv))
                };
                for (p, v) in values {
                    self.emit(
                        Spv::Store,
                        &[p, self.mul(scale, self.ext(2, self.mul(v, inv)))],
                    );
                }
            }
            Op::Checkpoint { restore } => {
                // Only X and its FFN normalization Y cross a router cut.
                // Logits are dead until the last chunk of the last stage.
                let local = self.add(self.times(row, 2048), linear);
                let saved = self.add(self.times(pos, 2048), linear);
                for (src, dst) in [(X, LOGITS), (Y, LOGITS + CTX * 2048)] {
                    if restore {
                        self.put(src, local, self.get(dst, saved));
                    } else {
                        self.put(dst, saved, self.get(src, local));
                    }
                }
            }
            Op::Tap(slot, stride) => {
                // Dense Nanbeige never uses the MoE mix arena. Capture
                // post-FFN hidden state before the inter-loop norm.
                let i = self.add(self.times(row, 3072), linear);
                self.put(
                    MIX + slot * 3072,
                    self.add(self.times(row, stride), linear),
                    self.sum(self.get(X, i), self.get(R, i)),
                );
            }
            Op::Embed(d, fmt) => {
                let token = self.val(Spv::Bitcast, U, &[self.get(IDS, pos)]);
                let w = self.weight(W, fmt, self.add(self.times(token, d), linear));
                self.put(X, self.add(self.times(row, d), linear), w);
            }
            Op::Mat {
                fmt,
                k,
                n,
                src,
                dst,
                pair,
                tile,
                ..
            } => {
                // During prefill each lane owns a column, broadcasting the
                // same activation addresses across the subgroup. Decode
                // splits K among lanes and reduces each dot product.
                let wide = tile > 1 && matches!(fmt, VECTOR | TRIPLES | EIGHT);
                let col = if wide { linear } else { col };
                let routed = dst == PANEL || dst == MIX;
                let output = if routed {
                    let id = self.val(
                        Spv::ConvertFToU,
                        U,
                        &[self.get(PICKS, self.add(self.times(row, 32), z))],
                    );
                    self.add(self.times(id, n), col)
                } else if n > 65535 {
                    self.add(self.times(z, n / 4), col)
                } else {
                    col
                };
                let first = self.times(row, tile);
                let panel_row = self.add(self.times(row, 16), z);
                let input = if src == PANEL {
                    panel_row
                } else if dst == LOGITS {
                    self.add(first, self.push(1))
                } else {
                    first
                };
                let target = if routed { panel_row } else { first };
                let strips = matches!(fmt, VECTOR | TRIPLES | EIGHT)
                    || (tile == 1 && matches!(fmt, 12 | 14) && k.is_multiple_of(16 * width));
                let stride = if wide {
                    16
                } else if strips {
                    16 * width
                } else if fmt == 0 {
                    width
                } else {
                    256
                };
                let sums = self.fold(
                    self.u(k / stride),
                    &vec![self.f(0.); (tile * if pair { 2 } else { 1 }) as usize],
                    |block, acc| {
                        let mut a = acc.to_vec();
                        if strips {
                            let c = if wide {
                                self.times(block, 16)
                            } else {
                                self.add(self.times(block, stride), self.times(lane, 16))
                            };
                            let wi = self.add(self.times(output, k), c);
                            let w = self.vector_weights(37, wi, fmt);
                            let u = pair.then(|| self.vector_weights(38, wi, fmt));
                            for t in 0..tile {
                                let base = self.add(self.times(self.plus(input, t), k), c);
                                for (j, &v) in w.iter().enumerate() {
                                    let x = self.get(src, self.plus(base, j as u32));
                                    let slot = &mut a[t as usize];
                                    *slot = self.sum(*slot, self.mul(x, v));
                                    if let Some(u) = &u {
                                        let slot = &mut a[(tile + t) as usize];
                                        *slot = self.sum(*slot, self.mul(x, u[j]));
                                    }
                                }
                            }
                            return a;
                        }
                        for j in (0..stride).step_by(width as usize) {
                            let c = self.add(self.times(block, stride), self.plus(lane, j));
                            let wi = self.add(self.times(output, k), c);
                            let w = self.weight(W, fmt, wi);
                            let u = pair.then(|| self.weight(UP, fmt, wi));
                            for t in 0..tile {
                                let x =
                                    self.get(src, self.add(self.times(self.plus(input, t), k), c));
                                let slot = &mut a[t as usize];
                                *slot = self.sum(*slot, self.mul(x, w));
                                if let Some(v) = u {
                                    let slot = &mut a[(tile + t) as usize];
                                    *slot = self.sum(*slot, self.mul(x, v));
                                }
                            }
                        }
                        a
                    },
                );
                let totals: Vec<_> = if wide {
                    sums
                } else {
                    sums.into_iter().map(|v| self.reduce(v)).collect()
                };
                let write = || {
                    for t in 0..tile {
                        let g = totals[t as usize];
                        let result = if pair {
                            self.mul(self.mul(g, self.sigmoid(g)), totals[(t + tile) as usize])
                        } else {
                            g
                        };
                        let channel = if routed { col } else { output };
                        self.put(
                            dst,
                            self.add(self.times(self.plus(target, t), n), channel),
                            result,
                        );
                    }
                };
                if wide {
                    write()
                } else {
                    self.leader(lane, write)
                }
            }
            Op::Norm {
                d,
                eps,
                add,
                dst,
                moe,
                grouped,
                tap,
            } => {
                // Four M2 subgroups share one RMS denominator. Subgroup
                // IDs and lane IDs are independent of local index ordering.
                let groups = 128 / width;
                let group = self.val(Spv::Load, U, &[39]);
                let local = self.val(Spv::Load, U, &[29]);
                let lane = self.add(self.times(group, width), local);
                let width = 128;
                let idx = |j| self.add(self.times(row, d), self.add(self.times(j, width), lane));
                let squares = self.fold(self.u(d / width), &[self.f(0.)], |j, a| {
                    let i = idx(j);
                    let mut x = self.get(X, i);
                    if add {
                        x = self.sum(x, self.get(R, i));
                        if moe {
                            let mix = self.fold(self.u(16), &[self.f(0.)], |slot, v| {
                                let scale =
                                    self.get(PICKS + 16, self.add(self.times(row, 32), slot));
                                let route = self.add(self.times(row, 16), slot);
                                let rank = if grouped {
                                    let e = self.index(PICKS, self.add(self.times(row, 32), slot));
                                    self.add(self.index(STARTS, e), self.index(RANKS, route))
                                } else {
                                    route
                                };
                                let y =
                                    self.get(MIX, self.add(self.times(rank, d), self.rem(i, d)));
                                let zero = self.val(Spv::FOrdEqual, BOOL, &[scale, self.f(0.)]);
                                vec![self.sum(
                                    v[0],
                                    self.val(
                                        Spv::Select,
                                        F,
                                        &[zero, self.f(0.), self.mul(scale, y)],
                                    ),
                                )]
                            });
                            x = self.sum(x, mix[0]);
                        }
                        self.put(X, i, x);
                        // Capture the exact residual before inter-loop or final normalization.
                        if let Some((slot, stride)) = tap {
                            self.put(
                                MIX + slot * d,
                                self.add(self.times(row, stride), self.rem(i, d)),
                                x,
                            );
                        }
                    }
                    vec![self.sum(a[0], self.mul(x, x))]
                });
                let partial = self.reduce(squares[0]);
                let shared = |i| self.val(Spv::AccessChain, 45, &[46, i]);
                self.leader(local, || self.emit(Spv::Store, &[shared(group), partial]));
                self.emit(Spv::ControlBarrier, &[self.u(2), self.u(2), self.u(264)]);
                let sum = (0..groups)
                    .map(|j| self.val(Spv::Load, F, &[shared(self.u(j))]))
                    .reduce(|x, y| self.sum(x, y))
                    .unwrap();
                let inv = self.ext(
                    32,
                    self.sum(self.ratio(sum, self.f(d as f32)), self.constant(F, eps)),
                );
                self.fold(self.u(d / width), &[], |j, _| {
                    let i = idx(j);
                    let norm = self.val(Spv::Bitcast, F, &[self.read(W, self.rem(i, d))]);
                    self.put(dst, i, self.mul(self.mul(self.get(X, i), inv), norm));
                    vec![]
                });
            }
            Op::Rope {
                heads,
                kv,
                base,
                neox,
            } => {
                let head = self.div(linear, 64);
                let j = self.rem(linear, 64);
                let angle = self.mul(
                    self.float(pos),
                    self.ext(
                        27,
                        self.mul(self.float(j), self.f(-f32::from_bits(base).ln() / 64.)),
                    ),
                );
                let (c, s) = (self.ext(14, angle), self.ext(13, angle));
                let pair = |h, count| {
                    let i = self.add(
                        self.times(self.add(self.times(row, count), h), 128),
                        if neox { j } else { self.times(j, 2) },
                    );
                    [i, self.plus(i, if neox { 64 } else { 1 })]
                };
                let rotate = |buf, [i, l]: [Id; 2]| {
                    let a = self.get(buf, i);
                    let b = self.get(buf, l);
                    [
                        self.sub(self.mul(a, c), self.mul(b, s)),
                        self.sum(self.mul(a, s), self.mul(b, c)),
                    ]
                };
                let qi = pair(head, heads);
                for (i, v) in qi.into_iter().zip(rotate(Q, qi)) {
                    self.put(Q, i, v);
                }
                let yes = self.id();
                let end = self.id();
                let test = self.val(Spv::ULessThan, BOOL, &[head, self.u(kv)]);
                self.emit(Spv::SelectionMerge, &[end, 0]);
                self.emit(Spv::BranchConditional, &[test, yes, end]);
                self.label(yes);
                let ki = pair(head, kv);
                let rotated = rotate(K, ki);
                if self.fp16_kv {
                    // Packed Nanbeige uses adjacent RoPE pairs. One invocation owns both halves.
                    assert!(!neox);
                    let offset = self.div(
                        self.add(
                            self.push(2),
                            self.add(self.times(pos, kv * 128), self.rem(ki[0], kv * 128)),
                        ),
                        2,
                    );
                    for (plane, values) in
                        [(0, rotated), (CTX * kv * 64, ki.map(|i| self.get(V, i)))]
                    {
                        let pair = self.val(Spv::CompositeConstruct, 6, &values);
                        let word = self.val(Spv::ExtInst, U, &[1, 58, pair]);
                        self.emit(
                            Spv::Store,
                            &[
                                self.ptr(KV, self.plus(offset, plane)),
                                self.val(Spv::Bitcast, F, &[word]),
                            ],
                        );
                    }
                } else {
                    for (i, v) in ki.into_iter().zip(rotated) {
                        let offset = self.add(
                            self.push(2),
                            self.add(self.times(pos, kv * 128), self.rem(i, kv * 128)),
                        );
                        self.emit(Spv::Store, &[self.ptr(KV, offset), v]);
                        self.emit(
                            Spv::Store,
                            &[
                                self.ptr(KV, self.plus(offset, CTX * kv * 128)),
                                self.get(V, i),
                            ],
                        );
                    }
                }
                self.emit(Spv::Branch, &[end]);
                self.label(end);
            }
            Op::Capture(d, slot, stride) => {
                let i = self.add(self.times(row, d), linear);
                let x = if d == 3072 {
                    self.sum(self.get(X, i), self.get(R, i))
                } else {
                    self.get(X, i)
                };
                let offset = self.add(self.plus(self.times(pos, stride), slot * d), linear);
                self.emit(
                    Spv::Store,
                    &[self.ptr(W, offset), self.val(Spv::Bitcast, U, &[x])],
                );
            }
            Op::Pack16(ctx, stride) => {
                // K is contiguous by channel, V by position. Each invocation
                // transposes a 2x2 panel so both stores own complete words.
                let layer = self.div(self.push(2), CTX * 512);
                let head = self.add(self.times(layer, 2), self.div(linear, 64));
                let ch = self.times(self.rem(linear, 64), 2);
                let p = self.add(self.push(0), self.times(row, 2));
                // The last word in each V column may contain one padded
                // position. Clear it even on a reused arena.
                let valid = self.val(
                    Spv::ULessThan,
                    BOOL,
                    &[self.plus(self.times(row, 2), 1), self.push(1)],
                );
                let second = |a| self.val(Spv::Select, F, &[valid, a, self.f(0.)]);
                let src = self.add(
                    self.push(2),
                    self.add(self.times(p, 256), self.times(linear, 2)),
                );
                let pack = |a, b| {
                    self.val(
                        Spv::ExtInst,
                        U,
                        &[1, 58, self.val(Spv::CompositeConstruct, 6, &[a, b])],
                    )
                };
                for j in 0..2 {
                    let k = self.plus(src, j * 256);
                    let ki = self.add(
                        self.times(self.add(self.times(head, ctx), self.plus(p, j)), 64),
                        self.rem(linear, 64),
                    );
                    self.emit(
                        Spv::Store,
                        &[self.ptr(W, ki), {
                            let a = self.read(KV, k);
                            let b = self.cache(self.plus(k, 1));
                            if j == 0 {
                                pack(a, b)
                            } else {
                                pack(second(a), second(b))
                            }
                        }],
                    );
                    let v = self.plus(src, CTX * 256 + j);
                    let vi = self.plus(
                        self.add(
                            self.times(
                                self.add(self.times(head, 128), self.plus(ch, j)),
                                stride / 2,
                            ),
                            self.div(p, 2),
                        ),
                        28 * 128 * ctx,
                    );
                    self.emit(
                        Spv::Store,
                        &[
                            self.ptr(W, vi),
                            pack(self.read(KV, v), second(self.cache(self.plus(v, 256)))),
                        ],
                    );
                }
            }
            Op::Pack8(ctx) => {
                // Two adjacent 34-byte Q8_0 blocks share a word. Stage
                // their halfwords before emitting 17 disjoint uint stores.
                let layer = self.div(self.push(2), CTX * 2048);
                let head = self.add(self.times(layer, 8), self.div(col, 2));
                let dst = self.add(
                    self.times(self.add(self.times(head, ctx), pos), 34),
                    self.times(self.rem(col, 2), 17),
                );
                let src = self.add(
                    self.push(2),
                    self.add(self.times(pos, 1024), self.times(col, 64)),
                );
                let shared = |i| self.val(Spv::AccessChain, 45, &[46, i]);
                for plane in 0..2 {
                    for block in 0..2 {
                        let base = self.plus(src, plane * CTX * 1024 + 32 * block);
                        let x = self.read(KV, self.add(base, lane));
                        let peak =
                            self.val(Spv::GroupNonUniformFMax, F, &[self.u(3), 0, self.ext(4, x)]);
                        let scale = self.ratio(peak, self.f(127.));
                        let safe = self.val(
                            Spv::Select,
                            F,
                            &[
                                self.val(Spv::FOrdEqual, BOOL, &[scale, self.f(0.)]),
                                self.f(1.),
                                scale,
                            ],
                        );
                        self.leader(lane, || {
                            let pair = self.val(Spv::CompositeConstruct, 6, &[scale, self.f(0.)]);
                            let bits = self.val(Spv::ExtInst, U, &[1, 58, pair]);
                            self.emit(Spv::Store, &[shared(self.u(block * 17)), self.float(bits)]);
                        });
                        let code = |j| {
                            let x = self.read(
                                KV,
                                self.add(base, self.plus(self.times(self.rem(lane, 16), 2), j)),
                            );
                            let q = self.ext(2, self.ratio(x, safe));
                            self.bits(self.val(Spv::ConvertFToS, U, &[q]), self.u(0), 8)
                        };
                        let pair = self.add(code(0), self.times(code(1), 256));
                        self.when(self.val(Spv::ULessThan, BOOL, &[lane, self.u(16)]), || {
                            self.emit(
                                Spv::Store,
                                &[shared(self.plus(lane, block * 17 + 1)), self.float(pair)],
                            )
                        });
                    }
                    self.emit(Spv::ControlBarrier, &[self.u(2), self.u(2), self.u(264)]);
                    self.when(self.val(Spv::ULessThan, BOOL, &[lane, self.u(17)]), || {
                        let half = |j| {
                            self.val(
                                Spv::ConvertFToU,
                                U,
                                &[self.val(
                                    Spv::Load,
                                    F,
                                    &[shared(self.plus(self.times(lane, 2), j))],
                                )],
                            )
                        };
                        let word = self.add(half(0), self.times(half(1), 65536));
                        self.emit(
                            Spv::Store,
                            &[
                                self.ptr(
                                    W,
                                    self.plus(self.add(dst, lane), plane * 44 * 8 * ctx * 34),
                                ),
                                word,
                            ],
                        );
                    });
                    self.emit(Spv::ControlBarrier, &[self.u(2), self.u(2), self.u(264)]);
                }
            }
            Op::Flash { heads, kv, gated } => {
                // A single SIMT32 subgroup owns four queries. Keep the
                // entire 4x4 causal tile in registers, including the running
                // maxima, softmax masses and unnormalized output vectors.
                let first = self.times(row, 4);
                let last = self.plus(self.add(self.push(0), first), 3);
                let queries = [0, 1, 2, 3].map(|t| {
                    let index = self.add(
                        self.times(self.add(self.times(self.plus(first, t), heads), col), 128),
                        lane,
                    );
                    (
                        index,
                        [0, 32, 64, 96].map(|j| self.get(Q, self.plus(index, j))),
                    )
                });
                let kv0 = self.add(
                    self.push(2),
                    self.add(self.times(self.div(col, heads / kv), 128), lane),
                );
                let mut init = [self.f(0.); 24];
                for r in init.as_chunks_mut::<6>().0 {
                    r[0] = self.f(-f32::MAX);
                }
                let result = self.fold(self.div(self.plus(last, 4), 4), &init, |tile, acc| {
                    let key = self.times(tile, 4);
                    let bases = [0, 1, 2, 3].map(|t| {
                        let p = self.val(Spv::ExtInst, U, &[1, 38, self.plus(key, t), last]);
                        self.add(kv0, self.times(p, kv * 128))
                    });
                    let load = |offset| {
                        bases.map(|base| {
                            [0, 32, 64, 96].map(|j| self.cache(self.plus(base, offset + j)))
                        })
                    };
                    let keys = load(0);
                    let values = load(CTX * kv * 128);
                    let mut next = Vec::with_capacity(24);
                    for (r, (_, q)) in queries.iter().enumerate() {
                        let pos = self.plus(self.add(self.push(0), first), r as u32);
                        let old = &acc[r * 6..r * 6 + 6];
                        let mut peak = old[0];
                        let scores = [0, 1, 2, 3].map(|t| {
                            let mut dot = self.f(0.);
                            for (&x, k) in q.iter().zip(keys[t]) {
                                dot = self.sum(dot, self.mul(x, k));
                            }
                            let score = self.mul(self.reduce(dot), self.f(1. / 128f32.sqrt()));
                            let masked =
                                self.val(Spv::ULessThan, BOOL, &[pos, self.plus(key, t as u32)]);
                            let score =
                                self.val(Spv::Select, F, &[masked, self.f(-f32::MAX), score]);
                            peak = self.val(Spv::ExtInst, F, &[1, 40, peak, score]);
                            score
                        });
                        let scale = self.ext(27, self.sub(old[0], peak));
                        let mut vector = [1, 2, 3, 4, 5].map(|i| self.mul(old[i], scale));
                        for (score, v) in scores.into_iter().zip(values) {
                            let prob = self.ext(27, self.sub(score, peak));
                            vector[0] = self.sum(vector[0], prob);
                            for (out, x) in vector[1..].iter_mut().zip(v) {
                                *out = self.sum(*out, self.mul(prob, x));
                            }
                        }
                        next.push(peak);
                        next.extend(vector);
                    }
                    next
                });
                for ((base, _), r) in queries.into_iter().zip(result.as_chunks::<6>().0) {
                    for (j, &v) in r[2..].iter().enumerate() {
                        let i = self.plus(base, j as u32 * 32);
                        let mut out = self.ratio(v, r[1]);
                        if gated {
                            out = self.mul(out, self.sigmoid(self.get(G, i)));
                        }
                        self.put(A, i, out);
                    }
                }
            }
            Op::Attend { heads, kv, gated } => {
                let q0 = self.add(self.times(self.add(self.times(row, heads), col), 128), lane);
                let kv0 = self.add(
                    self.push(2),
                    self.add(self.times(self.div(col, heads / kv), 128), lane),
                );
                let indices: Vec<_> = (0..128).step_by(width as usize).collect();
                let q: Vec<_> = indices
                    .iter()
                    .map(|&j| self.get(Q, self.plus(q0, j)))
                    .collect();
                let mut init = vec![self.f(0.); 2 + q.len()];
                init[0] = self.f(-f32::MAX);
                // Online softmax. Only already appended keys through this row are visible.
                let result = self.fold(self.plus(pos, 1), &init, |p, acc| {
                    let base = self.add(kv0, self.times(p, kv * 128));
                    let mut dot = self.f(0.);
                    for (&j, &x) in indices.iter().zip(&q) {
                        dot = self.sum(dot, self.mul(x, self.cache(self.plus(base, j))));
                    }
                    let score = self.mul(self.reduce(dot), self.f(1. / 128f32.sqrt()));
                    let m = self.val(Spv::ExtInst, F, &[1, 40, score, acc[0]]);
                    let scale = self.ext(27, self.sub(acc[0], m));
                    let prob = self.ext(27, self.sub(score, m));
                    let mut a = vec![m, self.sum(self.mul(acc[1], scale), prob)];
                    for (&j, &prev) in indices.iter().zip(&acc[2..]) {
                        a.push(self.sum(
                            self.mul(prev, scale),
                            self.mul(prob, self.cache(self.plus(base, CTX * kv * 128 + j))),
                        ));
                    }
                    a
                });
                for (&j, &v) in indices.iter().zip(&result[2..]) {
                    let i = self.plus(q0, j);
                    let mut out = self.ratio(v, result[1]);
                    if gated {
                        out = self.mul(out, self.sigmoid(self.get(G, i)));
                    }
                    self.put(A, i, out);
                }
            }
            Op::Winners => {
                // One subgroup per 256 logits. Inverted IEEE total order
                // gives +0 priority over -0. Invalid values sort first so
                // the host rejects the whole block even on a losing tile.
                let start = self.add(self.times(row, 166144), self.times(col, 256));
                let mut best = self.u(u32::MAX);
                let mut id = self.u(0);
                let mut nonzero = self.u(0);
                for j in 0..256 / width {
                    let i = self.plus(lane, j * width);
                    let v = self.get(LOGITS, self.add(start, i));
                    let bits = self.val(Spv::Bitcast, U, &[v]);
                    let mag = self.bits(bits, self.u(0), 31);
                    let finite = self.val(Spv::ULessThan, BOOL, &[mag, self.u(0x7f800000)]);
                    let positive = self.val(Spv::ULessThan, BOOL, &[bits, self.u(0x80000000)]);
                    let inv = self.val(Spv::BitwiseXor, U, &[bits, self.u(0x7fffffff)]);
                    let key = self.val(Spv::Select, U, &[positive, inv, bits]);
                    let key = self.val(Spv::Select, U, &[finite, key, self.u(0)]);
                    let better = self.val(Spv::ULessThan, BOOL, &[key, best]);
                    id = self.val(Spv::Select, U, &[better, i, id]);
                    best = self.val(Spv::Select, U, &[better, key, best]);
                    let zero = self.val(Spv::IEqual, BOOL, &[mag, self.u(0)]);
                    nonzero = self.val(Spv::Select, U, &[zero, nonzero, self.u(1)]);
                }
                let win = self.val(Spv::GroupNonUniformUMin, U, &[self.u(3), 0, best]);
                let tied = self.val(Spv::IEqual, BOOL, &[win, best]);
                let candidate = self.val(Spv::Select, U, &[tied, id, self.u(256)]);
                let pick = self.val(Spv::GroupNonUniformUMin, U, &[self.u(3), 0, candidate]);
                let count = self.val(Spv::GroupNonUniformIAdd, U, &[self.u(3), 0, nonzero]);
                self.leader(lane, || {
                    let dst = self.times(self.add(self.times(row, 649), col), 3);
                    self.put(X, dst, self.get(LOGITS, self.add(start, pick)));
                    self.put(X + 1, dst, self.float(self.add(self.times(col, 256), pick)));
                    self.put(X + 2, dst, self.float(count));
                });
            }
            Op::Clear => self.emit(
                Spv::Store,
                &[self.ptr(COUNTER_VIEW, self.plus(linear, COUNTS)), self.u(0)],
            ),
            Op::Bucket(tile) => {
                // One SIMT32 subgroup scans the 160 histogram bins.
                let mut base = self.u(0);
                for j in 0..5 {
                    let e = self.plus(lane, j * 32);
                    let n = self.div(
                        self.plus(self.read(COUNTER_VIEW, self.plus(e, COUNTS)), tile - 1),
                        tile,
                    );
                    let offset = self.val(Spv::GroupNonUniformIAdd, U, &[self.u(3), 2, n]);
                    let start = self.add(base, offset);
                    base = self.add(
                        base,
                        self.val(Spv::GroupNonUniformIAdd, U, &[self.u(3), 0, n]),
                    );
                    self.put(STARTS, e, self.float(self.times(start, tile)));
                    self.fold(n, &[], |i, _| {
                        self.put(TILES, self.add(start, i), self.float(e));
                        vec![]
                    });
                }
                self.leader(lane, || self.put(STARTS + 160, self.u(0), self.float(base)));
            }
            Op::Gather => {
                let slot = self.add(self.times(row, 16), z);
                let expert = self.index(PICKS, self.add(self.times(row, 32), z));
                let rank = self.add(self.index(STARTS, expert), self.index(RANKS, slot));
                self.put(
                    GATHER,
                    self.add(self.times(rank, 2048), linear),
                    self.get(Y, self.add(self.times(row, 2048), linear)),
                );
            }
            Op::Route(scale, bucket) => {
                // Rank biased sigmoid scores, then normalize the original probabilities.
                let count = 160u32.div_ceil(width);
                let mut scores = Vec::new();
                let mut probs = Vec::new();
                let mut ids = Vec::new();
                for j in 0..count {
                    let id = self.plus(lane, j * width);
                    let safe = self.rem(id, 160);
                    let prob = self.sigmoid(self.get(SCORES, self.add(self.times(row, 160), safe)));
                    let biased = self.sum(prob, self.val(Spv::Bitcast, F, &[self.read(W, safe)]));
                    let valid = self.val(Spv::ULessThan, BOOL, &[id, self.u(160)]);
                    scores.push(self.val(Spv::Select, F, &[valid, biased, self.f(-f32::MAX)]));
                    probs.push(prob);
                    ids.push(id);
                }
                let mut weights = Vec::new();
                let mut total = self.f(0.);
                for slot in 0..16 {
                    let best = scores
                        .iter()
                        .copied()
                        .reduce(|a, b| self.val(Spv::ExtInst, F, &[1, 40, a, b]))
                        .unwrap();
                    let winner = self.val(Spv::GroupNonUniformFMax, F, &[self.u(3), 0, best]);
                    let mut pick = self.u(159);
                    for (&score, &id) in scores.iter().zip(&ids).rev() {
                        pick = self.val(
                            Spv::Select,
                            U,
                            &[self.val(Spv::FOrdEqual, BOOL, &[score, winner]), id, pick],
                        );
                    }
                    let id = self.val(Spv::GroupNonUniformUMin, U, &[self.u(3), 0, pick]);
                    let mut local = self.f(0.);
                    for ((s, &i), &p) in scores.iter_mut().zip(&ids).zip(&probs) {
                        let chosen = self.val(Spv::IEqual, BOOL, &[i, id]);
                        *s = self.val(Spv::Select, F, &[chosen, self.f(-f32::MAX), *s]);
                        local = self.val(Spv::Select, F, &[chosen, p, local]);
                    }
                    let weight = self.reduce(local);
                    total = self.sum(total, weight);
                    weights.push(weight);
                    self.leader(lane, || {
                        self.put(PICKS + slot, self.times(row, 32), self.float(id));
                        if bucket {
                            let rank = self.val(
                                Spv::AtomicIAdd,
                                U,
                                &[
                                    self.ptr(COUNTER_VIEW, self.plus(id, COUNTS)),
                                    self.u(1),
                                    self.u(0),
                                    self.u(1),
                                ],
                            );
                            self.put(RANKS + slot, self.times(row, 16), self.float(rank));
                        }
                    });
                }
                self.leader(lane, || {
                    let multiplier = self.ratio(
                        self.constant(F, scale),
                        self.val(Spv::ExtInst, F, &[1, 40, total, self.f(1e-20)]),
                    );
                    for (j, w) in weights.into_iter().enumerate() {
                        self.put(
                            PICKS + 16 + j as u32,
                            self.times(row, 32),
                            self.mul(w, multiplier),
                        );
                    }
                });
            }
        }
    }
}

pub(super) fn emit(
    op: Op,
    width: u32,
    fp16_kv: bool,
    fp16_prompt: bool,
    decode_rows: u32,
    narrow: bool,
    replay: bool,
) -> Vec<u32> {
    let s = Shader {
        decode_rows,
        narrow,
        replay,
        fp16_kv,
        fp16_prompt,
        width,
        next: Cell::new(53),
        constants: RefCell::default(),
        body: RefCell::default(),
        block: Cell::new(31),
        // Mesa otherwise unrolls the 64-step float router dot and spills.
        loop_control: if matches!(
            op,
            Op::Mat {
                fmt: 0 | 12 | 14 | VECTOR | TRIPLES | EIGHT,
                ..
            }
        ) {
            2
        } else {
            0
        },
    };
    let coop = matches!(
        op,
        Op::Mat {
            cooperative: true,
            ..
        }
    );
    s.kernel(op);
    let [zero, one, two, scope, eight, size] = [0, 1, 2, 3, 8, 1024].map(|x| s.u(x));
    let nil = s.f(0.);
    // Header, capabilities, GLSL.std.450 import and GLCompute main.
    let mut words = vec![0x07230203, 0x00010600, 0, s.next.get(), 0];
    let mut e = |opcode, args: &[u32]| inst(&mut words, opcode, args);
    for capability in [1, 61, 63] {
        e(Spv::Capability, &[capability]);
    }
    if coop {
        if fp16_prompt {
            e(Spv::Capability, &[9]);
        }
        e(Spv::Capability, &[6022]);
        e(Spv::Capability, &[5345]);
        let name: Vec<_> = b"SPV_KHR_cooperative_matrix\0\0"
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        e(Spv::Extension, &name);
    }
    e(
        Spv::ExtInstImport,
        &[1, 0x4c534c47, 0x6474732e, 0x3035342e, 0],
    );
    e(Spv::MemoryModel, &[0, if coop { 3 } else { 1 }]);
    let mut interface = vec![5, 30, 0x6e69616d, 0, 20, 21, 22, 23, 24, 25, 26, 37, 38];
    if narrow {
        interface.push(INPUT_VIEW);
    }
    let norm = matches!(op, Op::Norm { .. });
    let multi = narrow || norm;
    let counters = matches!(op, Op::Clear | Op::Bucket(_) | Op::Route(_, true));
    if counters {
        interface.push(COUNTER_VIEW);
    }
    if multi {
        interface.extend([29, 39]);
    }
    if coop || norm || matches!(op, Op::Pack8(_)) {
        interface.push(46);
    }
    e(Spv::EntryPoint, &interface);
    e(
        Spv::ExecutionMode,
        &[
            30,
            17,
            if narrow {
                width * DECODE_SUBGROUPS
            } else if norm {
                128
            } else {
                width
            },
            1,
            1,
        ],
    );
    // Bindings 0 and 1 each expose scalar and aligned uvec4 views.
    // Bindings 2 and 3 are scratch and KV. Push constants carry the
    // absolute position, skipped head rows and layer KV offset.
    for id in [7, 8] {
        e(Spv::Decorate, &[id, 6, 4]);
    }
    for id in [9, 10, 14] {
        e(Spv::Decorate, &[id, 2]);
        e(Spv::MemberDecorate, &[id, 0, 35, 0]);
    }
    for i in 1..3 {
        e(Spv::MemberDecorate, &[14, i, 35, i * 4]);
    }
    for id in 20..24 {
        e(Spv::Decorate, &[id, 34, 0]);
        e(Spv::Decorate, &[id, 33, id - 20]);
    }
    if counters {
        e(Spv::Decorate, &[COUNTER_VIEW, 34, 0]);
        e(Spv::Decorate, &[COUNTER_VIEW, 33, 2]);
    }
    if narrow {
        e(Spv::Decorate, &[INPUT_VIEW, 34, 0]);
        e(Spv::Decorate, &[INPUT_VIEW, 33, 2]);
    }
    e(Spv::Decorate, &[33, 6, 16]);
    e(Spv::Decorate, &[34, 2]);
    e(Spv::MemberDecorate, &[34, 0, 35, 0]);
    for id in 37..=38 {
        e(Spv::Decorate, &[id, 34, 0]);
        e(Spv::Decorate, &[id, 33, id - 37]);
    }
    if multi {
        e(Spv::Decorate, &[29, 11, 41]);
        e(Spv::Decorate, &[39, 11, 40]);
    }
    e(Spv::Decorate, &[25, 11, 26]);
    e(Spv::Decorate, &[26, 11, 29]);
    e(Spv::TypeInt, &[U, 32, 0]);
    e(Spv::TypeFloat, &[F, 32]);
    e(Spv::TypeBool, &[BOOL]);
    e(Spv::TypeVector, &[5, U, 3]);
    e(Spv::TypeVector, &[6, F, 2]);
    e(Spv::TypeRuntimeArray, &[7, U]);
    e(Spv::TypeRuntimeArray, &[8, F]);
    e(Spv::TypeStruct, &[9, 7]);
    e(Spv::TypeStruct, &[10, 8]);
    e(Spv::TypePointer, &[11, 12, 9]);
    e(Spv::TypePointer, &[12, 12, U]);
    e(Spv::TypePointer, &[13, 12, F]);
    e(Spv::TypePointer, &[19, 12, 10]);
    e(Spv::TypeStruct, &[14, U, U, U]);
    e(Spv::TypePointer, &[15, 9, 14]);
    e(Spv::TypePointer, &[16, 9, U]);
    e(Spv::TypePointer, &[17, 1, 5]);
    e(Spv::TypePointer, &[18, 1, U]);
    e(Spv::TypeVector, &[32, U, 4]);
    e(Spv::TypeRuntimeArray, &[33, 32]);
    e(Spv::TypeStruct, &[34, 33]);
    e(Spv::TypePointer, &[35, 12, 34]);
    e(Spv::TypePointer, &[36, 12, 32]);
    if narrow {
        e(Spv::Variable, &[35, INPUT_VIEW, 12]);
    }
    e(Spv::Variable, &[35, 37, 12]);
    e(Spv::Variable, &[35, 38, 12]);
    if counters {
        e(Spv::Variable, &[11, COUNTER_VIEW, 12]);
    }
    e(Spv::Variable, &[11, W, 12]);
    e(Spv::Variable, &[11, UP, 12]);
    e(Spv::Variable, &[19, DATA, 12]);
    e(Spv::Variable, &[19, KV, 12]);
    e(Spv::Variable, &[15, 24, 9]);
    e(Spv::Variable, &[17, 25, 1]);
    e(Spv::Variable, &[18, 26, 1]);
    if multi {
        for id in [29, 39] {
            e(Spv::Variable, &[18, id, 1]);
        }
    }
    e(Spv::TypeVoid, &[27]);
    e(Spv::TypeFunction, &[28, 27]);
    let mut constants: Vec<_> = s.constants.into_inner().into_iter().collect();
    constants.sort_unstable_by_key(|v| v.1);
    for ((ty, value), id) in constants {
        e(Spv::Constant, &[ty, id, value]);
    }
    if coop {
        if fp16_prompt {
            e(Spv::TypeFloat, &[49, 16]);
            for (id, usage) in [(50, zero), (51, one)] {
                e(Spv::TypeMatrix, &[id, 49, scope, eight, eight, usage]);
            }
        }
        for (id, usage) in [(40, zero), (41, one), (42, two)] {
            e(Spv::TypeMatrix, &[id, F, scope, eight, eight, usage]);
        }
        e(Spv::ConstantComposite, &[42, 47, nil]);
    }
    if coop || norm || matches!(op, Op::Pack8(_)) {
        e(
            Spv::TypeArray,
            &[
                43,
                F,
                if coop || matches!(op, Op::Pack8(_)) {
                    size
                } else {
                    eight
                },
            ],
        );
        e(Spv::TypePointer, &[44, 4, 43]);
        e(Spv::TypePointer, &[45, 4, F]);
        e(Spv::Variable, &[44, 46, 4]);
    }
    e(Spv::Function, &[27, 30, 0, 28]);
    e(Spv::Label, &[31]);
    words.extend(s.body.into_inner());
    inst(&mut words, Spv::Return, &[]);
    inst(&mut words, Spv::FunctionEnd, &[]);
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validate() {
        use std::{
            io::Write,
            process::{Command, Stdio},
        };
        let validator = Command::new("spirv-val").arg("--version").output().is_ok();
        for width in [32, 64] {
            let ops = [
                Op::Checkpoint { restore: true },
                Op::Checkpoint { restore: false },
                Op::Pack8(4096),
                Op::Pack16(4096, 4096),
                Op::Capture(2048, 0, 10240),
                Op::Flash {
                    heads: 32,
                    kv: 2,
                    gated: true,
                },
                Op::Winners,
                Op::Clear,
                Op::Bucket(32),
                Op::Gather,
                Op::Mat {
                    fmt: 12,
                    k: 2048,
                    n: 512,
                    src: GATHER,
                    dst: PANEL,
                    pair: true,
                    tile: 8,
                    cooperative: true,
                },
                Op::Mat {
                    fmt: VECTOR,
                    k: 3072,
                    n: 10752,
                    src: Y,
                    dst: H,
                    pair: true,
                    tile: 16,
                    cooperative: true,
                },
                Op::Mat {
                    fmt: EIGHT,
                    k: 3072,
                    n: 166144,
                    src: Y,
                    dst: LOGITS,
                    pair: false,
                    tile: 8,
                    cooperative: true,
                },
                Op::Quant {
                    src: K,
                    d: 1024,
                    block: 32,
                },
                Op::Quant {
                    src: H,
                    d: 10752,
                    block: 256,
                },
                Op::Mat {
                    fmt: TRIPLES,
                    k: 3072,
                    n: 10752,
                    src: Y,
                    dst: H,
                    pair: true,
                    tile: 32,
                    cooperative: true,
                },
                Op::Mat {
                    fmt: TRIPLES,
                    k: 3072,
                    n: 10752,
                    src: Y,
                    dst: H,
                    pair: true,
                    tile: 1,
                    cooperative: false,
                },
                Op::Tap(2, 9216),
                Op::Norm {
                    d: 3072,
                    eps: 1e-5f32.to_bits(),
                    add: true,
                    dst: X,
                    moe: false,
                    grouped: false,
                    tap: Some((2, 9216)),
                },
                Op::Embed(2048, 12),
                Op::Norm {
                    d: 2048,
                    eps: 1e-6f32.to_bits(),
                    add: true,
                    dst: Y,
                    moe: true,
                    grouped: true,
                    tap: None,
                },
                Op::Rope {
                    heads: 32,
                    kv: 2,
                    base: 5e6f32.to_bits(),
                    neox: true,
                },
                Op::Attend {
                    heads: 32,
                    kv: 2,
                    gated: true,
                },
                Op::Route(3.66f32.to_bits(), true),
            ];
            for op in ops
                .into_iter()
                .chain(
                    [(1, false), (8, false), (16, false), (32, true)]
                        .into_iter()
                        .flat_map(|(tile, cooperative)| {
                            [true, false].map(|pair| Op::Mat {
                                fmt: VECTOR,
                                k: 3072,
                                n: 10752,
                                src: Y,
                                dst: if pair { H } else { Q },
                                pair,
                                tile,
                                cooperative,
                            })
                        }),
                )
                .chain(
                    [12, 14, VECTOR, TRIPLES, EIGHT]
                        .into_iter()
                        .flat_map(|fmt| {
                            [(true, 32), (false, 64)].map(|(pair, tile)| Op::Mat {
                                fmt,
                                k: 2048,
                                n: 512,
                                src: Y,
                                dst: if pair { H } else { Q },
                                pair,
                                tile,
                                cooperative: true,
                            })
                        }),
                )
                .chain([0, 8, 12, 14, VECTOR, COMPACT, EIGHT].map(|fmt| Op::Mat {
                    fmt,
                    k: 2048,
                    n: 512,
                    src: Y,
                    dst: PANEL,
                    pair: true,
                    tile: 1,
                    cooperative: false,
                }))
            {
                for half in [false, true] {
                    let op = if half && matches!(op, Op::Rope { .. }) {
                        Op::Rope {
                            heads: 48,
                            kv: 8,
                            base: 120e6f32.to_bits(),
                            neox: false,
                        }
                    } else {
                        op
                    };
                    let rows = match op {
                        Op::Mat {
                            fmt: TRIPLES,
                            tile: 1,
                            ..
                        } => {
                            if half {
                                8
                            } else {
                                7
                            }
                        }
                        _ if half => 4,
                        _ => 1,
                    };
                    let m2 = width == 32
                        && !half
                        && matches!(
                            op,
                            Op::Mat {
                                fmt: TRIPLES | EIGHT,
                                tile: 1,
                                dst: H | Q | LOGITS,
                                ..
                            }
                        );
                    let shapes = [(rows, false)]
                        .into_iter()
                        .chain((1..=8).filter(|_| m2).map(|m| (m, m == 1)));
                    for (rows, narrow, replay) in shapes
                        .map(|(m, n)| (m, n, false))
                        .chain((width == 32 && op.replay_position()).then_some((1, false, true)))
                    {
                        let words = emit(op, width, half, half, rows, narrow, replay);
                        assert_eq!(words, emit(op, width, half, half, rows, narrow, replay));
                        if validator {
                            let mut child = Command::new("spirv-val")
                                .args(["--target-env", "vulkan1.3", "-"])
                                .stdin(Stdio::piped())
                                .spawn()
                                .unwrap();
                            child
                                .stdin
                                .take()
                                .unwrap()
                                .write_all(
                                    &words
                                        .into_iter()
                                        .flat_map(u32::to_le_bytes)
                                        .collect::<Vec<_>>(),
                                )
                                .unwrap();
                            assert!(
                                child.wait().unwrap().success(),
                                "{op:?}, M={rows}, narrow={narrow}"
                            );
                        }
                    }
                }
            }
        }
    }
}
