"""Run one test module of the repository with the RViz simulator replaced by a stand-in that does nothing."""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.algorithms.strategy_synthesis.adversarial_game as adv  # noqa: E402


class NoSim:
    """The real class starts roslaunch and calls ROS services."""

    def spin_up_sim(self):
        """Nothing to start."""

    def terminate_sim(self):
        """Nothing to stop."""

    def send_command(self, act_name, loc=""):
        """Ignore the motion command."""


adv.run_rviz_sim = NoSim
module = sys.argv.pop(1)
runpy.run_module(module, run_name="__main__", alter_sys=True)
