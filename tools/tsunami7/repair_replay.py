#!/usr/bin/env python3
"""T7 B1. Run from the checkout with python3 tools/tsunami7/repair_replay.py.
--arm uses the Cargo aarch64-unknown-linux-gnu linker & runner (QEMU -cpu max).
On X Elite with production ggml, pass --live TARGET.gguf DFLASH.gguf edits.jsonl
(one {"prompt": "...", "workload":"edit"} per line, optional T5-B profiles).
Profiles use tools/tsunami4/extent_oracle.py's schema under profiles.extent
and profiles.repair. Collect independent earlier profiles keyed by offset and
the printed trie keys. Run >=30 paired edits and a separate non-edit set.
Keep cold and warm prompts in separate workloads. Use the same residency
and pinning throughout. "rounds" is [commits, microseconds] in time order.
Missing physical profiles fail the live screen. Payload is logical packed
expert bytes, not measured DRAM. The synthetic screen uses a constant union.
The benchmark builds an isolated test binary. No server or manifest edits.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def replace(path, needle, value, count=1):
    data = path.read_text()
    if data.count(needle) != count:
        raise RuntimeError(f"Review benchmark tap in {path.name}: {needle}")
    path.write_text(data.replace(needle, value))


# Single-engine, single-request test process. Read the existing FETCH or
# grouped CPU dispatch IDs, never call the router again. Record the logical
# union once per layer even when both paths run. No pointer/FFI changes.
TAP = """
#[derive(Default)]
pub struct RepairTap {
    pub routes: [[[u8;8];4];16],
    pub mask: [[u8;4];16],
    pub bytes: [[u64;20];2],
}
pub static REPAIR_TAP: std::sync::Mutex<Option<RepairTap>> = std::sync::Mutex::new(None);
impl RepairTap {
    fn observe(l:usize, size:usize, ids:impl Iterator<Item=(usize,usize,usize)>) {
        if l>=40 {return}
        let mut lock=REPAIR_TAP.lock().unwrap();
        let Some(t)=lock.as_mut() else {return};
        let mut seen=[false;256];
        for (lane,slot,id) in ids {
            if lane>=16 || slot>=8 || id>=256 {continue}
            seen[id]=true;
            if matches!(l,1|3|5|7) {
                t.routes[lane][l/2][slot]=id as u8;
                t.mask[lane][l/2]|=1<<slot;
            }
        }
        t.bytes[l/20][l%20]=(seen.iter().filter(|&&v|v).count()*size) as u64;
    }
}
"""


def gate_arm_selftests(engine):
    # These two existing tests call the ARM-only graph object directly.
    # Keep them linked on ARM. There is no graph on the x86 stub build.
    for name in ("qwen4_two_wave_conditional_head_bitwise_exact",
                 "qwen4_lever_a_verify_relax_cpp_and_rust_walk"):
        replace(engine, f"fn {name}()", f'#[cfg(target_arch="aarch64")] fn {name}()')


def instrument(work):
    server = work / "crates/server/src"
    graph = work / "crates/qwen4exp/src/qwen4_experts.rs"
    engine = server / "qwen4_engine.rs"
    extent = server / "extent_tree.rs"
    gate_arm_selftests(engine)
    with graph.open("a") as f:
        f.write(TAP)
    replace(graph, "sh.fetched_layer = l;", """
        RepairTap::observe(l, 2*g.gate_bytes+g.down_bytes,
            sh.dec_ids.iter().enumerate().map(|(i,&e)|(i/8,i%8,e as usize)));
        sh.fetched_layer = l;""")
    replace(graph, "let nd = sh.b_experts.len();", """
        RepairTap::observe(l, 2*g.gate_bytes+g.down_bytes,
            sh.b_experts.iter().flat_map(|&id| sh.b_buckets[id as usize].iter()
                .map(move |&(t,s)|(t as usize,s as usize,id as usize))));
        let nd = sh.b_experts.len();""", 2)
    with (server / "route_repair_tests.rs").open("a") as f:
        f.write((server / "route_repair_live.rs").read_text())
    replace(extent, "pub struct Request {", """pub struct Request {
        pub repair: Option<super::route_repair::Repair>,
        pub payload: u64,
        pub proposal_ns: u64,""")
    replace(extent, "table: Table::new(binding),", """table: Table::new(binding),
        repair: None, payload:0, proposal_ns:0,""")
    replace(engine, "if let Some(tree) = req.select(", """
        if let Some(r) = req.repair.as_mut().filter(|_| incumbent.len>1) {
            let now=std::time::Instant::now();
            r.graft(&mut trie,incumbent.tokens[1],pos,choose.is_some());
            req.proposal_ns=now.elapsed().as_nanos() as u64;
        }
        if let Some(tree) = req.select(""")
    replace(engine, "let (n_active, commit_m) = if need_all_logits {", """
        use qwen4exp::qwen4_experts::REPAIR_TAP;
        let measure = self.extent.is_some() && choose.is_none();
        if measure {*REPAIR_TAP.lock().unwrap()=Some(Default::default());}
        let (n_active, commit_m) = if need_all_logits {""")
    replace(engine, "req.commit(n_active, &path[..commit_m], &argmaxes);", """
        if measure {
            let tap=REPAIR_TAP.lock().unwrap().take().unwrap();
            req.payload+=tap.bytes.iter().flatten().sum::<u64>();
            if let Some(r)=req.repair.as_mut() {
                let now=std::time::Instant::now();
                let signatures=std::array::from_fn(|i|
                    (tap.mask[i]==[255;4]).then_some(tap.routes[i]));
                r.record_commit(pos,self.dflash2.as_ref().unwrap().sam.tokens(),
                    vslice,pslice,&path[..commit_m],&argmaxes,&signatures);
                req.proposal_ns+=now.elapsed().as_nanos() as u64;
            }
        }
        req.commit(n_active, &path[..commit_m], &argmaxes);""")


def prepare(work):
    for directory in ("crates", "tools/oxe2", "vendor", ".cargo", "tests", "npu"):
        shutil.copytree(ROOT / directory, work / directory,
                        ignore=shutil.ignore_patterns("target"), dirs_exist_ok=True)
    for name in ("Cargo.lock", "Cargo.toml"):
        shutil.copy2(ROOT / name, work / name)
    instrument(work)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reservation():
    # Read the tighter of host and cgroup v2 headroom. No live experiment
    # without a known budget. Check before loading the expert cache.
    info = Path("/proc/meminfo").read_text().split("MemAvailable:")[1]
    headroom = int(info.split()[0]) * 1024
    root = Path("/sys/fs/cgroup")
    group = next(x[3:] for x in Path("/proc/self/cgroup").read_text().splitlines()
                 if x.startswith("0::"))
    path = (root / group.lstrip("/")).resolve()
    if not path.is_relative_to(root) or not (root / "cgroup.controllers").exists():
        raise RuntimeError("unknown cgroup memory budget")
    while path != root:
        limit = (path / "memory.max").read_text().strip()
        if limit != "max":
            headroom = min(headroom, int(limit) - int((path / "memory.current").read_text()))
        path = path.parent
    if headroom < 2**20:
        raise RuntimeError("no room for ledger")
    return 2**20


def fixtures(args, stream):
    model, draft, prompts = (x.resolve() for x in args.live)
    config = dict(model=str(model), draft=str(draft), reserved=reservation())
    print(json.dumps(config), file=stream)
    print(json.dumps(dict(sha256=[digest(x) for x in (model, draft, prompts)],
                          affinity=sorted(os.sched_getaffinity(0)), os=list(os.uname()))))
    rng = random.Random(7)
    with prompts.open("rb") as f:
        for i in range(512):
            line = f.readline(1 << 20)
            if not line:
                return i
            row = json.loads(line)
            arms = ["last", "sam", "dflash", "extent", "repair"]
            rng.shuffle(arms)
            row["order"] = ["plain"] + arms
            row.setdefault("workload", "edit")
            data = json.dumps(row)
            if len(data) >= (1 << 20) - 1:
                raise ValueError("oversized fixture")
            print(data, file=stream)
        if f.read(1):
            raise ValueError("split into batches of at most 512 prompts")
        return 512


def rate(rows):
    return sum(r["outputs"] for r in rows) / sum(r["seconds"] for r in rows)


def evaluate(rows, count):
    if len(rows) != 6 * count or not count:
        raise RuntimeError("incomplete benchmark")
    for workload in sorted({r["workload"] for r in rows}):
        arms = {}
        for r in rows:
            if r["workload"] == workload:
                arms.setdefault(r["arm"], []).append(r)
        repair = arms.pop("repair")
        n = len(repair)
        rng = random.Random(17)
        ratios = []
        for _ in range(2000):
            picks = rng.choices(range(n), k=n)
            def sample(arm):
                return rate([arm[i] for i in picks])
            ratios.append(sample(repair) / max(map(sample, arms.values())))
        lower = sorted(ratios)[99]
        def accepted_per_mib(arm):
            size = sum(r["payload"] for r in arm)
            return sum(r["outputs"] - r["passes"] for r in arm) * 2**20 / size if size else 0
        base = accepted_per_mib(arms["extent"])
        gain = accepted_per_mib(repair) / base if base else 0
        ns = sorted(t for r in repair for t in r["ns"])
        p95 = ns[len(ns) * 95 // 100] if ns else None
        latencies = sorted(t for r in repair for _, t in r["rounds"])
        cold = [r["rounds"][0][1] for r in repair]
        misses = [i for i, row in enumerate(repair) if not row["hits"]]
        miss_speed = (rate([repair[i] for i in misses]) /
                      rate([arms["extent"][i] for i in misses])) if misses else None
        enough = n >= 30 and sum(r["seconds"] for r in repair) > 60
        eligible = (enough and lower > 1.10 and gain >= 1.15 and p95 is not None
                    and p95 < 500000 and sum(r["hits"] for r in repair) > 0
                    and all(r["physical"] for r in arms["extent"] + repair))
        print(json.dumps(dict(workload=workload, pairs=n, repair_tps=rate(repair),
                              controls={k: rate(v) for k, v in arms.items()},
                              accepted_per_logical_mib_ratio=gain, paired_lower95=lower,
                              proposal_p95_ns=p95, miss_only_speed=miss_speed,
                              first_round_mean_us=sum(cold) / len(cold),
                              round_p50_us=latencies[len(latencies) // 2],
                              round_p95_us=latencies[len(latencies) * 95 // 100],
                              screen_pass=eligible, auto=False)))


def replay(rows):
    if len(rows) != 9:
        raise RuntimeError("missing replay cells")
    # Same 16 rows, one synthetic distinct union of 40 x 32 Q4_K experts
    # for each arm. Only the time ledger comes from the report.
    mib = 40 * 32 * 1769472 / 2**20
    for noise in (0, 25, 50):
        cells = {r["mode"]: r for r in rows if r["noise"] == noise}
        def accepted(k):
            return 7 * cells[k]["correct"] / cells[k]["events"]
        gain = accepted("both") / max(accepted("suffix"), accepted("routes"))
        mean = 1 + accepted("both")
        print(json.dumps(dict(synthetic=True, noise=noise, mean_committed=mean,
                              accepted_per_model_mib=accepted("both") / mib,
                              accepted_per_mib_ratio=gain, gain_gate=gain >= 1.15,
                              modeled_vs_three_at_40ms=mean * 40 / (3 * 45.5),
                              board_gate="unmeasured", auto=False)))
        if noise == 0 and gain < 1.15:
            raise RuntimeError("clean synthetic gain below gate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", nargs=3, type=Path, metavar=("MODEL", "DRAFT", "JSONL"))
    mode.add_argument("--arm", action="store_true")
    args = parser.parse_args()
    target = ROOT / "target"
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as tmp, tempfile.TemporaryFile(
            mode="w+", dir=target) as stream:
        work = Path(tmp)
        prepare(work)
        cmd = ["cargo", "test", "--locked", "-p", "server", "--features", "flash", "--lib"]
        if args.arm:
            cmd += ["--target", "aarch64-unknown-linux-gnu"]
        if args.live:
            count = fixtures(args, stream)
            stream.seek(0)
            cmd += ["--release", "route_repair::tests::live_pairs", "--", "--ignored"]
        else:
            cmd += ["route_repair", "--"]
        cmd += ["--nocapture", "--test-threads=1"]
        rows = []
        with subprocess.Popen(cmd, cwd=work, stdin=stream, stdout=subprocess.PIPE,
                              text=True) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                if "B1 {" in line:
                    rows.append(json.loads(line.split("B1 ", 1)[1]))
        if proc.returncode:
            raise SystemExit(proc.returncode)
        if args.live:
            evaluate(rows, count)
        else:
            replay(rows)


if __name__ == "__main__":
    main()
