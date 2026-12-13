"""Reproduce the external Round 2 suite without distributing problem text."""

import hashlib
import json
import random
import sys
from pathlib import Path


def rows(fn):
    import pyarrow.parquet as pq

    columns = "name description private_tests input_file output_file source cf_contest_id cf_rating"
    for batch in pq.ParquetFile(fn).iter_batches(1, columns=columns.split()):
        yield batch.to_pylist()[0]


def generate(root):
    r = random.Random(94175)
    N = 440
    a = []
    seen = set()
    for fn in ["test.parquet", "valid.parquet", "train.parquet"] + [
        f"{i:05}.parquet" for i in range(1, 5)
    ]:
        for x in rows(root / fn):
            c = x["cf_contest_id"]
            t = x["private_tests"]
            if (
                x["source"] != 2
                or c <= 0
                or c in seen
                or not t["input"]
                or x["input_file"]
                or x["output_file"]
            ):
                continue
            if (
                len(x["description"]) > 20000
                or len(t["input"]) != len(t["output"])
                or not all(s.strip() for s in t["output"])
            ):
                continue
            seen.add(c)
            a.append(
                {
                    "id": "code-" + str(c),
                    "group": "code",
                    "src": fn,
                    "name": x["name"],
                    "rating": x["cf_rating"],
                    "prompt": x["description"]
                    + "\nReturn only a complete Rust 2021 program for stdin/stdout, standard library only. Overflow checks enabled.",
                    "gold": list(zip(t["input"], t["output"])),
                }
            )
        print(fn, len(a), flush=True)
    assert len(a) >= N
    a = a[:N]
    m = list(map(json.loads, (root / "math.jsonl").open()))
    r.shuffle(m)
    for x in m[:N]:
        a.append(
            {
                "id": "math-" + x["unique_id"],
                "group": "math",
                "level": x["level"],
                "prompt": x["problem"]
                + "\nSolve step by step. End with a line FINAL: followed by just the answer in LaTeX, without math delimiters or boxing.",
                "gold": x["answer"],
            }
        )
    for i in range(N):
        key = r.randrange(10**8, 10**9)
        value = r.randrange(10**7)
        seq = r.randrange(1, 1000)
        a.append(
            {
                "id": f"tool-{i}",
                "group": "tool",
                "prompt": f"Emit only a JSON function call with exactly name (string: record), arguments (object with exactly id string, amount integer, active boolean). Ignore the canceled amount {value + 4}. Record id 00{key} with amount {value} and active {str(bool(i % 2)).lower()}. No Markdown.",
                "gold": {
                    "name": "record",
                    "arguments": {
                        "id": "00" + str(key),
                        "amount": value,
                        "active": bool(i % 2),
                    },
                },
            }
        )
        a.append(
            {
                "id": f"long-{i}",
                "group": "long",
                "seed": i + 812,
                "seq": seq,
                "key": key,
                "gold": f"{seq} {value}",
            }
        )
    r.shuffle(a)
    assert len({x["id"] for x in a}) == 4 * N
    data = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in a).encode()
    if (
        hashlib.sha256(data).hexdigest()
        != "87966bd3486187487e79d2ddaf654d91fc31bd24d031cc28e88e1c3dc6f79aca"
    ):
        raise ValueError("Round 2 suite digest mismatch")
    return data


if __name__ == "__main__":
    data = generate(Path(sys.argv[1]))
    with open(sys.argv[2], "xb") as f:
        f.write(data)
