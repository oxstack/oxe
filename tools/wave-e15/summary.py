"""Read bench.sh stdout and check each seed and each timing order."""

import statistics
import sys
from collections import defaultdict

pairs = defaultdict(dict)
for line in sys.stdin:
    name, groups, seed, pair, ref, asm = line.split()
    batch = pairs[name, int(groups), int(seed)]
    if int(pair) in batch:
        raise ValueError("duplicate pair")
    batch[int(pair)] = int(ref) / int(asm)

for name in ("iq2s", "iq4xs", "iq4nl"):
    for groups in (0, 1):
        medians = []
        wins = 0
        for seed in (1, 2, 3):
            batch = pairs[name, groups, seed]
            if set(batch) != set(range(153)):
                raise ValueError(f"incomplete batch for {name} {groups} {seed}")
            for order in (0, 1):
                if statistics.median(batch[i] for i in range(order, 153, 2)) <= 1:
                    raise ValueError(f"no win for {name} {groups} {seed} order {order}")
            medians.append(f"{statistics.median(batch.values()):.3f}")
            wins += sum(ratio > 1 for ratio in batch.values())
        print(name, groups, *medians, f"{wins}/459")
