"""Run the M5 scoreboard from the repo root with isolated local model clones."""
import argparse
import json
import urllib.request
from pathlib import Path

import live
import wave_m3 as bench

TOOLS = [dict(type="function", function=dict(name="edit_file", parameters=dict(
    type="object", required=["path", "old_string", "new_string"],
    properties={k: dict(type="string") for k in ("path", "old_string", "new_string")})))]
EDIT = '''Return only one JSON tool call {"name":"edit_file","arguments":{...}}.
Replace this entire function in src/lib.rs. Use path, old_string and new_string.
Change the error message to "missing key" and leave all other text unchanged.
Escape quotes and newlines in both strings.
pub fn lookup(map: &HashMap<String, String>, key: &str) -> Result<String, String> {
    match map.get(key) {
        Some(value) => Ok(value.clone()),
        None => Err(format!("unknown key: {}", key)),
    }
}'''
TRAIT = '''Implement Store for MemoryStore in Rust. Output only the impl block.
use std::collections::HashMap;
struct MemoryStore { data: HashMap<String, String> }
trait Store {
    fn get(&self, key: &str) -> Option<String>;
    fn insert(&mut self, key: String, value: String) -> Option<String>;
    fn remove(&mut self, key: &str) -> Option<String>;
    fn contains(&self, key: &str) -> bool;
}'''


def cases(arm):
    standard = live.prepare()
    if arm in ("repeat-main", "repeat-auto", "repeat-q8"):
        for _ in range(5):
            yield "4k", *standard["4k"], False
        return
    if arm == "q8":
        yield "4k", *standard["4k"], False
        yield from long_cases(include_segment=True)
        return
    for name in ("4k", "prose", "code", "edit", "warm", "sample"):
        yield name, *standard[name], name in ("edit", "warm")
    for name, text in (("tool", EDIT), ("trait", TRAIT)):
        body = dict(messages=[dict(role="user", content=text)], return_tokens=True,
                    chat_template_kwargs=dict(enable_thinking=False))
        ids = live.post("/apply-template", body, "prep")["tokens"]
        yield name, ids, 192, False
    if arm in ("main", "auto"):
        yield "16k", *standard["16k"], False
        yield from long_cases()


def long_cases(include_segment=False):
    ids = bench.agent.prompts(live.URL, 16384)[2]
    assert len(ids) == 16456
    yield "20480", ids[:4024] + ids, 16, False
    yield "16456", ids, 16, True
    edited = ids.copy()
    for pos in (12200, 15000):
        edited = edited.copy()
        edited[pos] = 16 if edited[pos] != 16 else 17
        yield str(pos), edited, 16, True
    if include_segment:
        yield "segment", ids, 16, False


def measure(name, ids, limit, cache, _sampled):
    row = bench.measure(name, ids, limit, cache, name == "sample", TOOLS if name == "tool" else None)
    with urllib.request.urlopen(live.URL + "/props", timeout=10) as response:
        props = json.load(response)
    row["oracle_cumulative"] = props["compiler_oracle"]
    row["speculative"] = props["speculative"]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "model", "out"):
        parser.add_argument(key, type=Path)
    drafts = {"escape": "OXE_TOOL_ESCAPE_SAM", "schema": "OXE_TOOL_SCHEMA_SPEC",
              "oracle": "OXE_COMPILER_ORACLE"}
    parser.add_argument("arms", nargs="+", choices=[
        "main", "auto", "ple", "head", "tools", "q8", *drafts,
        "repeat-main", "repeat-auto", "repeat-q8"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        flags = {}
        if arm in ("ple", "head", "tools", *drafts):
            flags["OXE_METAL_PLE_ASYNC_L0"] = "1"
            flags["OXE_METAL_HEAD_EARLY_STOP"] = str(int(arm == "head"))
        if arm in ("q8", "repeat-q8"):
            flags.update(OXE_METAL_KV_Q8_SELF="1", OXE_METAL_LONG_CHAIN_SEGMENT="1",
                         OXE_TURN_STATE_LADDER="1")
        if arm == "tools":
            flags.update(dict.fromkeys(drafts.values(), "1"))
        elif arm in drafts:
            flags[drafts[arm]] = "1"
        result = bench.run(args, arm, False, flags=flags, prepare=cases, measure_case=measure)
        (args.out / (arm+".json")).write_text(json.dumps(result, indent=2)+"\n")
        if arm == "auto":
            control = json.loads((args.out / "main.json").read_text())
            assert len(control["rows"]) == len(result["rows"]) == 13
            for ref, row in zip(control["rows"], result["rows"]):
                for key in ("case", "input_sha256", "tokens", "exactness_sha256"):
                    assert row[key] == ref[key], (row["case"], key)
                assert row["case"] == "sample" or row["exactness_sha256"]
            print("13 returned ID arrays and 12 greedy receipts matched main")
