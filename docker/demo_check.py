"""Compare the results of the demo and print PASS or FAIL."""
import json
import os
import sys


def load(name):
    """One JSON result; empty when the run failed."""
    try:
        with open(os.path.join(sys.argv[1], name), encoding="utf-8") as fin:
            return json.load(fin)
    except (OSError, ValueError):
        return {}


def text(name):
    """One text output."""
    with open(os.path.join(sys.argv[1], name), encoding="utf-8") as fin:
        return fin.read()


mono, part, own, small = load("mono.json"), load("part.json"), load("own.json"), load("own_test.json")
fig5a, own5a = load("fig5a.json"), load("own_fig5a.json")
b25 = own.get("B25", {})
counts = [b25.get("leaves"), b25.get("states"), b25.get("edges")]
checks = {
    "authors' quantitative-game tests pass": "OK" in text("unit.txt").split(),
    "regret example: 7 in both": "Min Regret value is 7.0" in text("regret.txt") and small.get("B10", {}).get("regret") == 7,
    "min-max value equal in the three solvers": mono.get("minmax") == part.get("minmax") == own.get("minmax") is not None,
    "optimal regret equal in the three solvers": mono.get("regret") == part.get("regret") == b25.get("regret") is not None,
    "best-response graph has the same leaves, nodes, edges":
        mono.get("gbr_leaves_states_edges") == part.get("gbr_leaves_states_edges") == counts,
    "62,800 nodes at B=35 as in the paper, authors' code and own solver":
        (fig5a.get("gbr_leaves_states_edges") or [0, 0])[1] == own5a.get("B35", {}).get("states") == 62800,
    "295,496 nodes at B=80 as in the paper, own solver": own5a.get("B80", {}).get("states") == 295496,
}
for name, good in checks.items():
    print(f"[demo] {'ok  ' if good else 'BAD '} {name}")
if mono and part:
    print(f"[demo] solve time: Partitioned {part['synthesis_s']:.1f} s, Monolithic {mono['synthesis_s']:.1f} s (not a check)")
print("[demo] RESULT:", "PASS" if all(checks.values()) else "FAIL")
sys.exit(0 if all(checks.values()) else 1)
