"""Independent explicit solver (written for this replication; shares no code with the repository).

Reads a benchmark problem, builds the two-player game from the PDDL semantics and solves the min-max
and the regret game by plain value iteration. With --toolbox the same graph is also given to the authors' explicit solver.
"""
import argparse
import json
import math
import os
import re
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INF = math.inf


class Game:
    """Explicit game graph: succ[state] = list of (action, weight, [successors over human choices])."""

    def __init__(self, problem, formula, factor=3):
        self.factor = factor
        with open(problem, encoding="utf-8") as fin:
            text = re.sub(r";.*", "", fin.read())
        self.human = set(re.findall(r"(l\d+) - hbox_loc", text))
        self.locs = sorted(self.human | set(re.findall(r"(l\d+) - box_loc", text)))
        init = dict(re.findall(r"\(on (b\d+) (\w+)\)", text.split(":goal")[0]))
        self.start = ("ready", "else", tuple(init[b] for b in sorted(init)))
        # one or more F(conjunction) terms joined by "|"
        self.goal = [[(int(b), "l" + loc) for b, loc in re.findall(r"p(\d)(\d+)", part)]
                     for part in formula.split("|")]
        self.succ = {}
        todo = [self.start]
        while todo:
            state = todo.pop()
            if state in self.succ:
                continue
            self.succ[state] = list(self.moves(state))
            todo.extend(n for _, _, nxt in self.succ[state] for n in nxt if n not in self.succ)

    def is_goal(self, state):
        """True when the task formula holds."""
        return any(all(state[2][b] == loc for b, loc in part) for part in self.goal)

    def weight(self, loc):
        """1 near the human, factor (3 in the paper) away."""
        return 1 if loc in self.human else self.factor

    def moves(self, state):
        """Robot actions with all human answers."""
        kind, arg, pos = state
        if kind == "ready":
            for box, loc in enumerate(pos):
                yield self.edge(f"transit b{box}", loc, ("to", box, pos), state, target=box)
        elif kind == "to":
            loc = pos[arg]
            yield self.edge("grasp", loc, ("hold", loc, pos[:arg] + ("ee",) + pos[arg + 1:]), state, frozen=arg)
        else:
            held = pos.index("ee")
            for loc in self.locs:
                if loc not in pos and loc != arg:  # moving to the same place has no effect
                    yield self.edge(f"transfer {loc}", loc, ("hold", loc, pos), state)
            if arg not in pos:
                yield self.edge("release", arg, ("ready", arg, pos[:held] + (arg,) + pos[held + 1:]), state, blocked=arg)

    def edge(self, name, loc, nxt, state, target=None, frozen=None, blocked=None):
        """One robot action; the human may move one box between human locations at the same time."""
        pos, out = state[2], [nxt]
        for box, cur in enumerate(pos):
            if cur not in self.human or box == frozen:
                continue
            for dst in self.human:
                if dst in pos or dst == blocked:
                    continue
                new = nxt[2][:box] + (dst,) + nxt[2][box + 1:]
                # the box the robot is reaching for is taken away: the arm stays, ready, at the old place
                out.append(("ready", cur, new) if box == target else (nxt[0], nxt[1], new))
        return name, self.weight(loc), out

    def solve(self, worst):
        """Values of all states; worst = max (adversary) or min (cooperative human)."""
        val = {s: 0 if self.is_goal(s) else INF for s in self.succ}
        change = True
        while change:
            change = False
            for state, acts in self.succ.items():
                if self.is_goal(state):
                    continue
                new = min((w + worst(val[n] for n in nxt) for _, w, nxt in acts), default=INF)
                if new < val[state]:
                    val[state], change = new, True
        return val

    def regret(self, budget):
        """Optimal regret with energy budget, number of inner nodes, leaves and edges of the best-response graph."""
        coop = self.solve(min)
        layers = [set() for _ in range(budget + 1)]
        layers[0].add((self.start, INF))
        steps, leaves, edges = {}, {}, 0
        for used in range(budget + 1):
            for state, best in layers[used]:
                cost = [min(used + w + coop[n] for n in nxt) for _, w, nxt in self.succ[state]]
                cost = [c if c <= budget else INF for c in cost]
                acts = []
                for idx, (_, w, nxt) in enumerate(self.succ[state]):
                    if used + w > budget:
                        edges += 1
                        continue
                    alt = min([best] + cost[:idx] + cost[idx + 1:])
                    edges += len(nxt)
                    acts.append([(n, used + w, alt) for n in nxt])
                    for n in nxt:
                        if self.is_goal(n):
                            leaves[(n, used + w, alt)] = used + w - min(used + w, alt)
                        else:
                            layers[used + w].add((n, alt))
                steps[(state, used, best)] = acts
        value = dict(leaves)
        for used in range(budget, -1, -1):
            for state, best in layers[used]:
                key = (state, used, best)
                value[key] = min((max(value[n] for n in nxt) for nxt in steps[key]), default=INF)
        return value[(self.start, 0, INF)], len(steps), len(leaves), edges


def toolbox(game, budget, minmax):
    """Solve the same graph with the authors' explicit solver (regret_synthesis_toolbox)."""
    sys.path.insert(0, ROOT)
    from regret_synthesis_toolbox.src.graph import graph_factory
    from regret_synthesis_toolbox.src.strategy_synthesis.value_iteration import ValueIteration
    from regret_synthesis_toolbox.src.strategy_synthesis.regret_str_synthesis import (
        RegretMinimizationStrategySynthesis)
    graph = graph_factory.get("TwoPlayerGraph", graph_name="g", config_yaml="config/g", save_flag=False)
    for state, acts in game.succ.items():
        graph.add_state(state, player="eve", ap="")
        if game.is_goal(state):
            graph.add_accepting_state(state)
            graph.add_weighted_edges_from([(state, state, 0)])
            continue
        for name, weight, nxt in acts:
            mid = (state, name)
            graph.add_state(mid, player="adam", ap="")
            graph.add_weighted_edges_from([(state, mid, weight)] + [(mid, n, 0) for n in nxt])
    graph.add_initial_state(game.start)
    rec, start = {}, time.time()
    if budget:
        reg = RegretMinimizationStrategySynthesis(graph, reg_factor=budget / minmax)
        reg.add_common_accepting_state()
        reg.edge_weighted_arena_finite_reg_solver(verbose=True)
        rec["toolbox_regret"] = float(reg.state_values[reg.graph_of_alternatives.get_initial_states()[0][0]])
    else:
        solver = ValueIteration(graph, competitive=True)
        solver.solve()
        rec["toolbox_minmax"] = float(solver.state_value_dict[game.start])
    rec["toolbox_s"] = time.time() - start
    rec["toolbox_nodes"] = len(graph._graph)
    return rec


def main():
    """Command line entry."""
    par = argparse.ArgumentParser()
    par.add_argument("--problem", required=True, help="path in the repository")
    par.add_argument("--formula", required=True)
    par.add_argument("--factor", type=int, default=3)
    par.add_argument("--budget", type=int, nargs="*", default=[])
    par.add_argument("--toolbox", action="store_true")
    args = par.parse_args()
    game = Game(os.path.join(ROOT, args.problem), args.formula, args.factor)
    minmax = game.solve(max)[game.start]
    rec = {"problem": args.problem, "ts_states": len(game.succ),
           "ts_edges": sum(len(n) for a in game.succ.values() for _, _, n in a), "minmax": minmax}
    for budget in args.budget:
        rec[f"B{budget}"] = dict(zip(("regret", "states", "leaves", "edges"), game.regret(budget)))
    if args.toolbox:
        rec.update(toolbox(game, args.budget[0] if args.budget else 0, minmax))
    rec["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
