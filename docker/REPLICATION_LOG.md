---
venue: IROS
year: 2023
repo: aria-systems-group__sym_quant_reactive_synth
url: https://github.com/aria-systems-group/sym_quant_reactive_synth
commit: 308ee90
paper: Efficient Symbolic Approaches for Quantitative Reactive Synthesis with Finite Tasks
languages: Python (Cython wrapper of CUDD)
ros: none for the planner (ROS 1 Noetic only for the optional RViz simulation)
upstream_docker: "Dockerfile (Ubuntu 20.04, ROS Noetic, MoveIt, taskit): not built, a slim image without ROS was enough"
replication_files: docker/Dockerfile, docker/Dockerfile.dockerignore, docker/demo.sh, docker/demo_check.py, docker/bench.py, docker/run_cells.py, docker/explicit_check.py, docker/run_tests.py
base_image: ubuntu:20.04
gpu_required: "no"
data: bundled (PDDL files)
demo: "authors' quantitative-game tests, regret example, and the 3-box 7-location benchmark (Monolithic and Partitioned), compared with an independent explicit solver"
run_command: "docker build -t symquant:demo -f docker/Dockerfile . && docker run --rm --init symquant:demo"
result: partial
result_detail: "solve-time claims mostly hold (Partitioned/Monolithic 7.8-20.4 in Fig. 4a for 10 or more locations, 7.5-24 in Fig. 5b; Explicit/Monolithic 7.9-21, paper at least 10); own solver gives identical values and graph sizes; ARIA LAB strategy found; the node counts of G_br (62,800 and 295,496) and the Boolean variables of the paper are obtained with the formula F(p01) | F(p17) (found later, see Test of this branch; the first runs used F(p01 & p22)); the last regret test fails in the authors' roll-out code, and the largest cells were not run"
fixes: "slim image without ROS; submodules fetched at the pinned commits; Spot from conda-forge; RViz client replaced by a stand-in at run time; ARIA LAB main.py pointed to the 5-box problem file (scratch copy)"
image_size: 2.53 GB
build_minutes: 2
work_minutes: 205
date: "2026-12-31"
---

**Read this first.** The sections up to the reviewer note describe the first replication, on another computer. It used the
formula `F(p01 & p22)` also for the regret benchmarks (Fig. 5), and so it missed the node and variable counts of the paper.
This was our choice, not a fault of the code: with `F(p01) | F(p17)` the counts agree exactly. See "Test of this branch".

## Summary
Symbolic (ADD) solvers for min-max and regret-minimizing robot strategies next to a human. The code runs, its results are
correct on every instance we checked with our own solver, and the Monolithic transition relation is faster than the
Partitioned one in all 25 pairs run. The label is `partial`: the paper's node and variable counts were not obtained (explained later, see above), one
unit test per regret module fails, one speed-up is under the claimed 10x, and the largest cells were not run.

## Repository
MIT. The four submodules are public and the pinned commits can be fetched. CUDD has a BSD-style licence, LTLf2DFA is LGPL-3;
the PyDD wrapper (in `cudd_and_wrapper`) has no licence file (`PKG-INFO`: "License: UNKNOWN").

## Steps
1. Criterion written before the first build , with one time-stamped amendment that drops 5c |O|=5.
2. Slim image. Errors on the way: LTLf2DFA needs its own `lark-parser` 0.12 (not the 0.9.0 pinned in the upstream Dockerfile,
   which its install replaces); it also writes a file in its package folder, so the demo user must own that folder.
3. Unit tests: 51 of 51 non-regret tests pass. In each of the 8 regret modules the last test (`test_5`) fails. Without ROS it
   stops at `roslaunch`; with the simulator stubbed it stops at defect 1. The regret values asserted before that point pass.
4. Benchmarks with `docker/bench.py`, which calls the authors' `FrankaSymbolicRegretSynthesis` (default of `main.py`), weights 3/1.
   With `main.py`'s `wgt_dict` of 1 and `weighting_factor=3`, `_create_weight_dict` gives 3 away from the human and 1 near: same as the paper.
5. Explicit baseline: our own graph builder feeding the authors' `regret_synthesis_toolbox` solvers. The authors' own graph
   builder is in another repository (PDDLtoSim) and was not used, so graph construction is not in the explicit time.
6. ARIA LAB from branch `exp/iros_lab_ex` (9ede888).

## Result
"Solve" = min-max + cooperative values + regret game, as printed by the authors' code. The paper does not say what its times
include. Mono and Partitioned ran side by side; load average 3-4 on 8 threads.

| Item | Paper | Ours |
|---|---|---|
| Fig. 4a Partitioned/Mono, L = 7,8,9,10,11,12,15 | "almost 10x" | 5.0, 10.8, 12.0, 14.9, 8.8, 20.4, 7.8 |
| Fig. 4b Partitioned/Mono, O = 2,4,5 | plot: about 3 at O=5 | 10.0, 16.6, 4.0 |
| Explicit/Mono, L = 7,8,9; O = 2 | at least 10x | 7.9 (miss), 14.3, 16.3; 21 |
| Fig. 5a Partitioned/Mono, B = 25,30,35,40,50,60,80 | Mono faster | 6.1, 4.8, 7.0, 5.1, 5.1, 3.7, 3.7 |
| Fig. 5b Partitioned/Mono, L = 8,9,10,11,12 | at least 3x | 10.1, 7.6, 13.8, 9.5, 24.1 (L=7 is 5a B=25: 6.1) |
| Fig. 5c Partitioned/Mono, O = 2,3,4 | Mono faster | 5.9, 6.7, 14.1 |
| G_br nodes B=35 / B=80 (3 boxes, 7 locations) | 62,800 / 295,496 | 29,774 / 131,231 with `F(p01 & p22)` (miss; explained later) |
| Boolean variables, 5c, O = 2,3,4 | 29, 36, 40 | 28, 34, 38 with `F(p01 & p22)` (miss; explained later) |
| Memory 5a / 5b / 5c, MB | 860 / 1040 / 1100 | CUDD 737 / 973 / 860; whole process 1359 / 2969 / 1858 |
| ARIA LAB, 5 boxes | strategy found, starts away from human | found: min-max 18, budget 23, regret 4; all placements in the robot region |

- Whole runs differ much less: in Fig. 5b Partitioned/Mono is only 1.03-1.12, because building the graphs in Python takes most
  of the time (L=12: 1060 s in total, 2.9 s of it solving).
- Own explicit solver (no shared code), 3 boxes, 7 locations: same min-max value (24), regret (0) and exactly the same leaves,
  nodes and edges of G_br at B = 25, 35, 80. On the unit-test example: min-max 8 and regret 7 (weight 2), as in the tests.
- The optimal regret is 0 in every benchmark cell run with this formula: the goal boxes start and end where the human cannot reach.
- ARIA LAB: the number of states and edges (90,369 / 496,507) equals the authors' saved output in the branch, but that output has
  min energy 21 and budget 27. The branch code prices moves between "else" and the robot region at 1, which may explain it (not tested).

Defects found
1. `src/algorithms/strategy_synthesis/adversarial_game.py:1115` uses `ts_tuple`, which is set only `if verbose` (line 1109):
   `UnboundLocalError` when `verbose=False`. The regret tests call it that way.
2. `adversarial_game.py:650` opens the RViz client, and so a taskit file under `/root/ws` (`config.py:4`), for every regret run.
3. `src/symbolic_graphs/strategy_synthesis_scripts/franka_hybrid_regret_main.py:454` does not pass `monolithic_tr`: with
   `REGRET_HYBRID` the min-max phase is always Partitioned. We did not run that class.
4. Same file, line 365: the "no winning strategy" assert compares the solver object with infinity, so it can never fail.
5. Branch `exp/iros_lab_ex`, `main.py:177-178`: loads the 2-box benchmark with the 5-box formula, so "just run the main script"
   ends in `KeyError: '(on b4 l2)'`. We changed the two paths to `franka_regret_world/test/` in a scratch copy.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/aria-systems-group__sym_quant_reactive_synth.git
cd aria-systems-group__sym_quant_reactive_synth
docker build -t sqrs -f docker/Dockerfile .
docker run --rm --init sqrs            # about 1 minute, ends with [demo] RESULT: PASS
docker run --rm --init -v <out>:/out sqrs python3 docker/bench.py --game regret --boxes 3 --locs 7 --budget 80 --tr mono --out /out/b80
```
`<out>` must be writable by uid 1001. The demo prints a segmentation fault after the regret test module: the authors' test
crashes at interpreter exit, after its results.

## Limitations / notes
- Not run (time budget): Fig. 4a L=20, Fig. 4b O=6, Fig. 5b L=15 (and the L=20 graph of 7e6 nodes), Fig. 5c O=5 and 6.
- Explicit baseline only on small cases, up to 0.74 GB. The paper's out-of-memory cases were not tested.
- The explicit times are single runs, not simultaneous with the symbolic ones; the CPU (i7-7700T) was shared. All times are single runs.
- The node counts differed by about 2.1-2.3 times because of our formula (found later, see "Test of this branch").
- No RViz simulation and no robot.


## Reviewer note (2026-12-31)
all 25 Partitioned/Monolithic ratios recomputed from the raw JSON files, same values; the five defects confirmed in the source.
  The min-max values 12, 24 and 36 agree with a hand count: 1, 2 or 3 goal boxes, 4 robot actions each, 3 units per action.

## Test of this branch

2027-01-01, second computer (Intel i7-11700KF, 8 cores, shared; containers with 3 CPUs and 16 GB), commit 308ee90, which is
still the current `master`. The pushes of 2026 went to other branches (the last one, 2026-04-17, to `feature/compose_benchmark`).
Image built without errors in 3 minutes.

**The node counts of the paper.** Checked with the problem file `varying_budget/p00.pddl` (same content as `varying_locs/p00.pddl`),
weights 3/1:

| G_br, 3 boxes, 7 locations | nodes B=35 | nodes B=80 | leaves (B=35 / 80) |
|---|---|---|---|
| Paper | 62,800 | 295,496 | - |
| `F(p01) \| F(p17)`, authors' code (Monolithic) | 62,800 | 295,496 | 11,354 / 43,881 |
| `F(p01) \| F(p17)`, own solver | 62,800 | 295,496 | 11,354 / 43,881 |
| `F(p01 & p22)`, authors' code at 3023a1e (2023-02-27) | 29,710 | 130,717 | 64 / 514 |

- The first replication reported 29,774 and 131,231: nodes plus leaves with `F(p01 & p22)`. The paper counts without the leaves.
- How it was found: other counting rules, weights, sizes, goal placements and the code of February 2023 did not give the numbers.
  A scan of "either or" formulas gave both exactly. `F(p01) | F(p17)` is in `config.py` ("Simple Formula"), was the active formula
  there in February 2023, and is the one of the regret unit tests. By symmetry three other formulas of the scan (`p18` for `p17`,
  `p20` for `p01`, as `F(p17) | F(p20)`) give the same counts, so the counts alone do not prove which one was used.
- With it the min-max value is 20, and 1.25 x 20 = 25 is the budget of Fig. 5b.
- The optimal regret is then 19 (not 0), and Boolean variables of Fig. 5c (|L| = 8, B = 1.25 x min-max value): 29 and 36 for |O| = 2 and 3, both relations, as in the paper; 40 for |O| = 4, as in the paper (Monolithic only; we stopped this run after all variables were created).
- |L| = 20 (`varying_locs/p08.pddl`, B = 25), own solver only: 2,714,611 nodes and 160,350 leaves; the paper says 7 x 10^6 nodes
  and 55 x 10^6 edges. Not explained.

**Solve-time pairs on this computer**, one run after another (never side by side), single runs. Load = 1-minute load average of the
host (16 threads) at the start of the Partitioned / Monolithic run.

| Cell | solve time Part. / Mono, s | ratio | complete run Part. / Mono, s | ratio | load |
|---|---|---|---|---|---|
| Fig. 4a, L=7, `F(p01 & p22)` | 1.46 / 0.26 | 5.6 | 3 / 2 | 1.48 | 6.7 / 7.9 |
| Fig. 4a, L=8, `F(p01 & p22)` | 5.84 / 0.54 | 10.7 | 10 / 5 | 2.15 | 7.5 / 7.5 |
| Fig. 4a, L=9, `F(p01 & p22)` | 11.86 / 0.73 | 16.3 | 21 / 10 | 2.07 | 7.4 / 7.2 |
| Fig. 4a, L=10, `F(p01 & p22)` | 15.85 / 1.20 | 13.2 | 35 / 23 | 1.50 | 8.7 / 7.2 |
| Fig. 4a, L=11, `F(p01 & p22)` | 16.76 / 1.47 | 11.4 | 53 / 43 | 1.24 | 7.0 / 6.6 |
| Fig. 4a, L=12, `F(p01 & p22)` | 54.03 / 2.75 | 19.6 | 123 / 76 | 1.62 | 6.6 / 3.8 |
| Fig. 5b, L=7, B=25, `F(p01) \| F(p17)` | 29.24 / 4.55 | 6.4 | 46 / 22 | 2.07 | 3.8 / 4.3 |
| Fig. 5b, L=8, B=25, `F(p01) \| F(p17)` | 59.34 / 7.16 | 8.3 | 110 / 56 | 1.97 | 4.2 / 3.3 |
| Fig. 5b, L=9, B=25, `F(p01) \| F(p17)` | 89.76 / 14.16 | 6.3 | 208 / 146 | 1.42 | 2.9 / 3.0 |
| Fig. 5b, L=10, B=25, `F(p01) \| F(p17)` | 204.20 / 28.35 | 7.2 | 507 / 324 | 1.57 | 6.1 / 4.6 |
| Fig. 5a, L=7, B=35, `F(p01) \| F(p17)` | 54.11 / 12.02 | 4.5 | 104 / 74 | 1.41 | 4.3 / 4.0 |

- Explicit/Monolithic for the min-max game with `F(p01 & p22)`: 10.6, 11.4 and 13.0 for L = 7, 8, 9 (2.77, 6.23 and 9.49 s; the explicit runs had a lower load, about 4, than the Monolithic ones, about 7.5). For the regret game at B = 25, L = 7 the explicit solver needs 42.3 s, including its own graphs, and gives the same regret, 19. Graph from our own builder (its time is not included).
- At B = 80 with `F(p01) | F(p17)` the Monolithic run took 474 s, 150 s of it solving; CUDD used 824 MB and the whole process 1727 MB (paper: at most 860 MB for the symbolic approaches).
- Own solver and authors' code have the same nodes and leaves at B = 25 for L = 7, 8, 9 and 10 (18,800, 38,491, 69,650 and 116,431 nodes).

**Tests.** The 51 other tests pass. In the 8 regret modules, run one by one without the simulator, the last test stops at
`adversarial_game.py:1115`. With `for e in curr_ts_tuple:` in this line, in a copy, all tests of the 8 modules pass. Python still
ends with a segmentation fault after the results of each module, with and without this change.

**Changes after the first replication**: `bench.py` has the option `--formula`; the demo has a fifth step with two more checks (the
node counts of the paper). The five checks of the first version are unchanged.

**Final test** from a fresh clone of this branch: build without errors, and the demo ended after 2 minutes with `[demo] RESULT: PASS` (all seven checks). Only this log was edited afterwards.
