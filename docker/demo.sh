#!/bin/bash
# Demo (a few minutes, CPU): the authors' symbolic solvers on the paper's 3-box, 7-location benchmark and on the
# regret example of the unit tests, compared with an independent explicit solver.
set -u
cd "$(dirname "$0")/.." || exit 1
OUT="${OUT:-$(mktemp -d)}"
P=pddl_files/iros23_pddl_files
echo "[demo] 1/5 authors' tests of the quantitative games"
python3 -m unittest discover -s tests.test_quantitative_games -b 2>&1 | tail -3 | tee "$OUT/unit.txt"
echo "[demo] 2/5 authors' regret test module (optimal regret 7, simulator stubbed)"
python3 docker/run_tests.py tests.test_regret_synthesis.test_hybrid_monolithic_reg_str_synth -bv > "$OUT/regret.txt" 2>&1
echo "[demo] (a 'Segmentation fault' line above, if any, comes after the results of this test module; see docker/REPLICATION_LOG.md)"
grep "Min Regret value" "$OUT/regret.txt"
python3 docker/explicit_check.py --problem tests/test_regret_synthesis/pddl_files/problem.pddl \
  --formula 'F(p01) | F(p17)' --factor 2 --budget 10 | tee "$OUT/own_test.json"
echo "[demo] 3/5 benchmark |O|=3 |L|=7 B=25 with the Monolithic and the Partitioned transition relation"
for tr in mono part; do
  python3 docker/bench.py --boxes 3 --locs 7 --game regret --budget 25 --tr "$tr" --out "$OUT/$tr" || echo "[demo] $tr failed"
done
echo "[demo] 4/5 own explicit solver on the same benchmark"
python3 docker/explicit_check.py --problem "$P/varying_locs/p00.pddl" --formula 'F(p01 & p22)' --budget 25 | tee "$OUT/own.json"
echo "[demo] 5/5 graph of best response of Fig. 5a: 62,800 nodes at B=35 and 295,496 at B=80 in the paper"
python3 docker/bench.py --boxes 3 --locs 7 --game regret --budget 35 --formula 'F(p01) | F(p17)' --out "$OUT/fig5a" || echo "[demo] fig5a failed"
python3 docker/explicit_check.py --problem "$P/varying_budget/p00.pddl" --formula 'F(p01) | F(p17)' --budget 35 80 | tee "$OUT/own_fig5a.json"
python3 docker/demo_check.py "$OUT"
