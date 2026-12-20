# demo.py
# Small interactive demo for the presentation.
# 1) type the queues and see what green time the fuzzy controller gives (step by step)
# 2) run a full simulation with any traffic seed and compare the controllers

import os
import numpy as np
from fuzzy_controller import FuzzyTrafficController, DEFAULT_PARAMS, RULES
from traffic_sim import simulate, make_arrivals, fixed_time_controller

names = {"L": "Low", "M": "Medium", "H": "High", "S": "Short"}
out_names = {"S": "Short", "M": "Medium", "L": "Long"}

if os.path.exists("results/best_params.npy"):
    best = np.load("results/best_params.npy")
else:
    print("(run main.py first to get the GA parameters, using default for now)")
    best = DEFAULT_PARAMS


def ask_green_time():
    ctrl = FuzzyTrafficController(best)
    qg = float(input("cars waiting on the green side: "))
    qr = float(input("cars waiting on the red side  : "))
    g, fg, fr, w, _ = ctrl.infer(qg, qr, details=True)
    print("\nStep 1 - fuzzification")
    print("  green side:", {names[k]: round(float(v), 2) for k, v in fg.items()})
    print("  red side  :", {names[k]: round(float(v), 2) for k, v in fr.items()})
    print("Step 2 - rules that fired")
    for (a, b, c), s in zip(RULES, w):
        if s > 0:
            print(f"  IF green is {names[a]} AND red is {names[b]} THEN time is {out_names[c]}   -> {s:.2f}")
    print("Step 3/4 - aggregation + COG")
    print(f"  ==> green time = {g:.1f} seconds\n")


def run_sim():
    seed = int(input("traffic seed (any number): "))
    arr = make_arrivals(seed)
    print(f"cars arrived: NS = {arr[:,0].sum()}, EW = {arr[:,1].sum()}")
    for name, c in [("Fixed 30 s", fixed_time_controller(30)),
                    ("Fuzzy", FuzzyTrafficController(DEFAULT_PARAMS)),
                    ("Fuzzy + GA", FuzzyTrafficController(best))]:
        r = simulate(c, arr, keep_history=True)
        print(f"  {name:12s} avg wait = {r['avg_wait']:6.2f} s   max queue = {r['max_queue']:.0f} cars")
    print()


while True:
    print("1) get green time for a queue")
    print("2) run simulation and compare")
    print("0) exit")
    c = input("> ").strip()
    if c == "1":
        ask_green_time()
    elif c == "2":
        run_sim()
    elif c == "0":
        break
