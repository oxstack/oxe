"""Seeded fixtures. Only materialize one large test or retrieval prompt at a time."""

import collections
import itertools
import json
import math
import random
import re

GROUPS = ("code", "math", "long", "tool")
PROBLEMS = (
    "sum of absolute differences over all unordered pairs of indices",
    "sum of pairwise products over all unordered pairs of indices",
    "maximum sum of a nonempty contiguous subarray",
    "number of nonempty contiguous subarrays whose sum is divisible by K",
    "sum of the largest K elements, counting duplicates",
    "minimum range (max minus min) of any K selected elements",
    "number of index pairs i < j with a[i] + a[j] = K",
    "maximum sum of selected elements with no two adjacent, allowing the empty set",
)


def answer(kind, a, k):
    if kind == 0:
        return sum((2 * i + 1 - len(a)) * x for i, x in enumerate(sorted(a)))
    if kind == 1:
        return (sum(a) ** 2 - sum(x * x for x in a)) // 2
    if kind == 2:
        best = end = a[0]
        for x in a[1:]:
            end = max(x, end + x)
            best = max(best, end)
        return best
    if kind == 3:
        counts = collections.Counter(x % k for x in itertools.accumulate(a, initial=0))
        return sum(n * (n - 1) // 2 for n in counts.values())
    if kind == 4:
        return sum(sorted(a)[-k:])
    if kind == 5:
        b = sorted(a)
        return min(y - x for x, y in zip(b, b[k - 1 :]))
    if kind == 6:
        c = collections.Counter(a)
        return sum(n * (c[k - x] - (2 * x == k)) for x, n in c.items()) // 2
    skip = take = 0
    for x in a:
        skip, take = max(skip, take), skip + x
    return max(skip, take)


def cases(i):
    rng = random.Random(i)
    for n in (1, 2, 17, 103, 300000):
        k = rng.randint(1, n)
        a = [rng.randint(-(10**12), 10**12) for _ in range(n)]
        if n == 1:
            a = [-(10**12)]
        if n == 2:
            a = [10**12, -(10**12)]
        if n == 17:
            a = [0, k, -k, 2 * k] * 4 + [k]
        yield f"{n} {k}\n" + " ".join(map(str, a)) + "\n", str(answer(i % 8, a, k) + i)


def generated(limit):
    for i in range(limit):
        rng = random.Random(94175 + i)
        yield {
            "id": f"code-{i}",
            "group": "code",
            "index": i,
            "prompt": (
                f"Find the {PROBLEMS[i % 8]}. Add {i} to the result and print that exact integer. "
                "stdin has n K then n signed integers a. 1 <= K <= n <= 300000, |a[i]| <= 10^12. "
                "Use O(n log n) or better. Return only a complete Rust 2021 stdin/stdout program, "
                "standard library only, overflow checks enabled."
            ),
        }
        a = 13 + i // 4
        b, c, d = rng.sample(range(13, 91), 3)
        question, result = (
            (
                f"A box has {a} red and {b} blue beads. How many unordered selections of 7 distinct beads contain at least 3 red and at least 2 blue?",
                sum(math.comb(a, j) * math.comb(b, 7 - j) for j in range(3, 6)),
            ),
            (
                f"For 1 <= j <= {a * b}, sum ({c}j+{d}) over j divisible by 3 or 7 but not both.",
                sum(
                    c * j + d
                    for j in range(1, a * b + 1)
                    if (j % 3 == 0) != (j % 7 == 0)
                ),
            ),
            (
                f"Let x_0={a}, x_(k+1)={b}x_k+{c}. Find the least nonnegative residue of x_{d} modulo 10007.",
                (a * b**d + c * ((b**d - 1) // (b - 1))) % 10007,
            ),
            (
                f"How many shortest unit lattice paths from (0,0) to ({a},{b}) avoid ({a // 2},{b // 2})?",
                math.comb(a + b, a)
                - math.comb(a // 2 + b // 2, a // 2)
                * math.comb(a + b - a // 2 - b // 2, a - a // 2),
            ),
        )[i % 4]
        yield {
            "id": f"math-{i}",
            "group": "math",
            "prompt": question
            + " Explain step by step. End with FINAL: followed by the integer without separators.",
            "gold": str(result),
        }
        key = rng.randrange(10**8, 10**9)
        seq = rng.randrange(1, 1000)
        amount = rng.randrange(10**7)
        active = bool(i % 2)
        yield {
            "id": f"tool-{i}",
            "group": "tool",
            "prompt": f"Emit only a JSON object with exactly name (string record) and arguments (object with exactly id string, amount integer, active boolean). Ignore canceled amount {amount + 4}. Record id 00{key}, amount {amount}, active {str(active).lower()}.",
            "gold": {
                "name": "record",
                "arguments": {"id": f"00{key}", "amount": amount, "active": active},
            },
        }
        yield {
            "id": f"long-{i}",
            "group": "long",
            "seed": i + 812,
            "key": key,
            "seq": seq,
            "gold": f"{seq} {amount}",
        }


def suite(path, limit):
    if not path:
        yield from generated(limit)
        return
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    counts = collections.Counter(x["group"] for x in rows)
    if counts != dict.fromkeys(GROUPS, 440) or len({x["id"] for x in rows}) != 1760:
        raise ValueError("need 440 unique tasks per group")
    seen = collections.Counter()
    for x in rows:
        seen[x["group"]] += 1
        if seen[x["group"]] <= limit:
            yield x


def render(x):
    if x["group"] != "long":
        return x["prompt"]
    r = random.Random(x["seed"])
    k = x["key"]
    s = x["seq"]
    v = int(x["gold"].split()[1])
    lines = [
        f"{k + 1 + i} signed {r.randrange(2000)} {r.randrange(10000000)}"
        for i in range(1900)
    ]
    for status, seq, amount in [
        ("signed", s - 1, v + 1),
        ("draft", s + 1, v + 2),
        ("revoked", s + 2, v + 3),
        ("signed", s, v),
    ]:
        lines.insert(r.randrange(len(lines) + 1), f"{k} {status} {seq} {amount}")
    return (
        "Rows are key status revision value. Only signed rows count.\n"
        + "\n".join(lines)
        + f"\nFor key {k}, find highest signed revision. Return only revision and value separated by one space."
    )


def strictjson(s):
    def pairs(a):
        if len(dict(a)) != len(a):
            raise ValueError
        return dict(a)

    return json.loads(
        s,
        object_pairs_hook=pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError()),
    )


def grade(x, s):
    g = x.get("gold")
    s = s.strip()
    if x["group"] == "math":
        m = re.findall(r"^FINAL:[ \t]*(.+)$", s, re.MULTILINE)
        return (
            "ok"
            if len(m) == 1
            and s.splitlines()[-1].startswith("FINAL:")
            and m[0].strip() == g.strip()
            else "math-format-or-value"
        )
    if x["group"] == "tool":
        try:
            return (
                "ok"
                if json.dumps(strictjson(s), sort_keys=True)
                == json.dumps(g, sort_keys=True)
                else "schema-or-value"
            )
        except (ValueError, RecursionError):
            return "invalid-json"
    if x["group"] == "long":
        return "ok" if s == g else "retrieval"
    from judge import judge

    m = re.fullmatch(r"```(?:rust|rs)?\s*\n(.*)\n```", s, re.DOTALL)
    return judge(m[1] if m else s, g if g is not None else cases(x["index"]))
