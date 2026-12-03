"""
====
test
====
"""

import condor as co


class MySystem(co.ODESystem):
    r = state()
    v = state()

    acc = parameter()

    dot[r] = v
    dot[v] = acc

    initial[r] = 0.0
    initial[v] = 1.0


class MySim(MySystem.TrajectoryAnalysis):
    tf = 20.0

    class Options:
        solver_failure_handler = ["TrajAnalysisPrintDebug"]


my_sim = MySim(acc=5e150)
