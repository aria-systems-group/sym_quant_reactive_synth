"""Run one benchmark cell with the authors' classes and write a JSON record (no upstream file is edited)."""
import argparse
import contextlib
import json
import os
import re
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from cudd import Cudd  # noqa: E402
import src.algorithms.strategy_synthesis.adversarial_game as adv  # noqa: E402
from src.symbolic_graphs.strategy_synthesis_scripts import (  # noqa: E402
    FrankaRegretSynthesis, FrankaSymbolicRegretSynthesis)

PDDL = os.path.join(ROOT, "pddl_files", "iros23_pddl_files")
BOX_FORMULA = ["F(p01)", "F(p01 & p22)", "F(p01 & p22)", "F(p01 & p22 & p43)", "F(p01 & p22 & p43)"]
LOC_FILE = {7: 0, 8: 1, 9: 2, 10: 3, 11: 4, 12: 5, 15: 6, 17: 7, 20: 8, 24: 9}


class NoSim:
    """Stand-in for the RViz simulator, which needs ROS."""

    def spin_up_sim(self):
        """Nothing to start."""

    def terminate_sim(self):
        """Nothing to stop."""

    def send_command(self, act_name, loc=""):
        """Ignore the motion command."""


class FixedBudget:
    """Used as reg_factor: min-max value times this object is the wanted budget B."""

    def __init__(self, budget):
        self.budget = budget

    def __rmul__(self, _value):
        return self.budget


def instance(boxes, locs):
    """Problem file and formula of a benchmark cell."""
    if boxes != 3:
        if locs != 8:
            raise ValueError("boxes vary only at 8 locations")
        return os.path.join(PDDL, "varying_boxes", f"p0{boxes - 2}.pddl"), BOX_FORMULA[boxes - 2]
    return os.path.join(PDDL, "varying_locs", f"p0{LOC_FILE[locs]}.pddl"), "F(p01 & p22)"


def main():
    """Command line entry."""
    par = argparse.ArgumentParser()
    par.add_argument("--boxes", type=int, default=3)
    par.add_argument("--locs", type=int, default=7)
    par.add_argument("--game", choices=["minmax", "regret"], default="minmax")
    par.add_argument("--tr", choices=["mono", "part"], default="mono")
    par.add_argument("--budget", type=int, default=0, help="0: 1.25 x min-max value")
    par.add_argument("--hybrid", action="store_true", help="graph of utility built explicitly")
    par.add_argument("--formula", help="task formula (default: the one listed in config.py for this benchmark file)")
    par.add_argument("--out", required=True, help="prefix of the .json and .log files")
    args = par.parse_args()

    adv.run_rviz_sim = NoSim
    found = {}
    for key, cls in (("minmax", adv.AdversarialGame), ("regret", adv.GraphofBRAdvGame)):
        def wrap(self, *a, _solve=cls.solve, _key=key, **k):
            res = _solve(self, *a, **k)
            found[_key] = self.init_state_value
            return res
        cls.solve = wrap

    problem, formula = instance(args.boxes, args.locs)
    formula = args.formula or formula
    manager = Cudd()
    cls = FrankaRegretSynthesis if args.hybrid else FrankaSymbolicRegretSynthesis
    load = os.getloadavg()[0]
    start = time.time()
    with open(args.out + ".log", "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        game = cls(domain_file=os.path.join(PDDL, "domain.pddl"), problem_file=problem, formulas=[formula],
                   manager=manager, sup_locs=[], top_locs=[],
                   weight_dict={"transit": 1, "grasp": 1, "transfer": 1, "release": 1, "human": 0},
                   ltlf_flag=True, dyn_var_ord=False, weighting_factor=3,
                   reg_factor=FixedBudget(args.budget) if args.budget else 1.25,
                   algorithm=None, verbose=False, print_layer=False)
        game.build_abstraction()
        try:
            game.solve(verbose=False, just_adv_game=args.game == "minmax", run_monitor=False,
                       monolithic_tr=args.tr == "mono")
        except SystemExit:  # the authors' code leaves this way after a min-max only run
            if args.game != "minmax":
                raise
    total = time.time() - start
    with open(args.out + ".log", encoding="utf-8") as log:
        text = log.read()

    def grab(pattern):
        hit = re.search(pattern, text)
        return float(hit.group(1)) if hit else None

    times = {"minmax_s": grab(r"Adv\. game on Original Graph: +([\d.e-]+)"),
             "cval_s": grab(r"computing cVals is: +([\d.e-]+)"),
             "regret_s": grab(r"min-max strs on the Graph of best Response: +([\d.e-]+)")}
    gbr = re.search(r"Graph of Best Response! Accepting Leaf nodes (\d+); Total states (\d+); Total edges (\d+)", text)
    rec = {**vars(args), "formula": formula, **found, **times,
           "synthesis_s": sum(v for v in times.values() if v is not None), "total_s": total,
           "abstraction_s": grab(r"constructing the abstraction: +([\d.e-]+)"),
           "ts_edges": grab(r"# of Edges in Franka Abstraction: (\d+)"),
           "ts_states": len(game.ts_handle.adj_map), "B": game.reg_energy_budget,
           "gbr_leaves_states_edges": [int(x) for x in gbr.groups()] if gbr else None,
           "bool_vars": manager.size(), "cudd_mb": manager.readMemoryInUse() / 1e6,
           "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "load": load}
    with open(args.out + ".json", "w", encoding="utf-8") as fout:
        json.dump(rec, fout)
    print(json.dumps(rec), flush=True)
    os._exit(0)  # skip CUDD clean-up at interpreter exit


if __name__ == "__main__":
    main()
