"""Teacher-forced prefix traces and exact minimum-time paths over measured blocks."""

import json
import math
import random
from collections import Counter

from tasks import suite

WIDTHS = (1, 4, 8, 12, 16)


def block(future, width, proposal, ms, **metadata):
    if len(proposal) > width - 1 or not math.isfinite(ms) or ms <= 0:
        raise ValueError("invalid proposal or block timing")
    agree = [x == y for x, y in zip(proposal, future)]
    accepted = agree.index(False) if False in agree else len(agree)
    return dict(
        width=width,
        proposal=proposal,
        agree=agree,
        accepted=accepted,
        commit=min(len(future), accepted + 1),
        ms=ms,
        **metadata,
    )


def oracle(steps, cost="ms"):
    """Remaining cost from position i depends on the next *committed* prefix."""
    costs = [0.0] * (len(steps) + 1)
    choices = {}
    for i in reversed(range(len(steps))):

        def total(b, i=i):
            return b[cost] + costs[i + b["commit"]]

        choices[i] = min(steps[i], key=total)
        costs[i] = total(choices[i])
    path = []
    i = 0
    while i < len(steps):
        b = choices[i]
        path.append((i, b["width"]))
        i += b["commit"]
    return costs[0], path


def elapsed(r):
    return r["timing"]["prompt_ms"] + r["timing"]["predicted_ms"]


def replay(server, p, future, width, mode):
    # Re-prime before each replay, including rejected lanes in the timed suffix.
    proposal = []
    draft_ms = 0.0
    detail = {}
    if width > 1:
        draft = server.ask(p, width - 1, mode)
        proposal = draft["tokens"]
        draft_ms = draft["timing"]["predicted_ms"]
        detail = {"draft_timing": draft["timing"], "draft_wall_ms": draft["wall_ms"]}
    server.ask(p[:-1], 1, speculative=False)
    verify = server.ask(p + proposal, 1, speculative=False)
    if verify["timing"]["cache_n"] != len(p) - 1:
        raise ValueError("suffix replay did not evaluate the entire intended block")
    return block(
        future,
        width,
        proposal,
        draft_ms + elapsed(verify),
        **detail,
        verify_timing=verify["timing"],
        verify_wall_ms=verify["wall_ms"],
        verify_ms=elapsed(verify),
        expected_cache_n=len(p) - 1,
    )


def collect(server, args, emit):
    rng = random.Random(94175)
    totals = Counter()
    source = "guardian" if args.native_guardian else "replay"
    for task in suite(args.suite, 440 if args.full else 10):
        if task["group"] not in ("code", "math"):
            continue
        p = server.ids(task["prompt"])
        teacher = server.ask(
            p, args.trace_tokens, cache_prompt=False, speculative=False
        )
        tokens = teacher["tokens"]
        emit(
            kind="teacher",
            id=task["id"],
            prompt=p,
            source=source,
            draft_mode="guardian" if args.native_guardian else args.draft_mode,
            **teacher,
        )
        steps = []
        for i in range(len(tokens)):
            prefix = p + tokens[:i]
            future = tokens[i:]
            widths = list(WIDTHS)
            rng.shuffle(widths)
            if args.native_guardian:
                result = server.ask(prefix, 1, "guardian", guardian_trace_widths=widths)
                if result["tokens"] != future[:1]:
                    raise ValueError("guardian diverged from teacher")
                measured = result["timing"]["guardian_blocks"]
                if sorted(b["width"] for b in measured) != list(WIDTHS):
                    raise ValueError("missing or duplicate Guardian widths")
                blocks = [
                    block(future, b["width"], b["proposal"], b["total_ms"], raw=b)
                    for b in measured
                ]
            else:
                blocks = [
                    replay(server, prefix, future, w, args.draft_mode) for w in widths
                ]
            emit(kind="step", id=task["id"], position=i, blocks=blocks)
            steps.append(blocks)
        ms, path = oracle(steps)
        totals.update(tokens=len(tokens), ms=ms)
        emit(kind="path", id=task["id"], ms=ms, path=path)
        if not args.native_guardian:
            floor, ideal = oracle(steps, "verify_ms")
            totals["verify_only_ms"] += floor
            emit(kind="free_draft_path", id=task["id"], ms=floor, path=ideal)
    rate = 1000 * totals["tokens"] / totals["ms"]
    row = dict(
        kind="oracle",
        source=source,
        **totals,
        tok_s=rate,
        at_least_150=rate >= 150,
        at_least_250=rate >= 250,
    )
    if not args.native_guardian:
        ceiling = 1000 * totals["tokens"] / totals["verify_only_ms"]
        row.update(
            free_draft_ceiling=ceiling,
            free_draft_150=ceiling >= 150,
            free_draft_250=ceiling >= 250,
        )
    emit(**row)
    print(json.dumps(row))
