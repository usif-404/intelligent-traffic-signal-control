# traffic_sim.py
# Simple simulation of one 4-way intersection with 2 phases:
#   phase 0 -> North/South green, East/West red
#   phase 1 -> East/West green, North/South red
# Time step = 1 second.

import numpy as np

SIM_TIME = 3600        # one hour of traffic
SAT_FLOW = 0.5         # cars leaving per second when green (1 car every 2 sec)
YELLOW = 3             # lost time between phases (yellow + all red)


def arrival_rate(t, direction):
    # cars per second for each direction
    # we make a "rush hour" peak in the middle of the hour
    # NS road is the main road so it has more cars than EW
    peak = np.exp(-((t - 1800) / 700.0) ** 2)
    if direction == 0:   # NS
        return 0.10 + 0.18 * peak
    else:                # EW
        return 0.06 + 0.10 * peak


def make_arrivals(seed):
    # generate the cars arriving every second for both directions
    # same seed = same traffic, so all controllers are compared on the same data
    rng = np.random.default_rng(seed)
    arr = np.zeros((SIM_TIME, 2), dtype=int)
    for t in range(SIM_TIME):
        for d in range(2):
            if rng.random() < arrival_rate(t, d):
                arr[t, d] = 1
    return arr


def simulate(controller, arrivals, keep_history=False):
    """
    controller(q_green, q_red) -> green time in seconds
    returns average waiting time per car (sec) and some other info
    """
    queue = [0.0, 0.0]
    phase = 0
    t = 0
    total_wait = 0.0       # sum of queue length each second = total car-seconds waited
    total_cars = arrivals.sum()
    history = []           # (t, qNS, qEW, phase)
    greens = []

    while t < SIM_TIME:
        other = 1 - phase
        g = controller(queue[phase], queue[other])
        g = int(round(g))
        greens.append((phase, g))

        # green period
        for _ in range(g):
            if t >= SIM_TIME:
                break
            queue[0] += arrivals[t, 0]
            queue[1] += arrivals[t, 1]
            queue[phase] = max(0.0, queue[phase] - SAT_FLOW)
            total_wait += queue[0] + queue[1]
            if keep_history:
                history.append((t, queue[0], queue[1], phase))
            t += 1

        # yellow / all red, nobody moves
        for _ in range(YELLOW):
            if t >= SIM_TIME:
                break
            queue[0] += arrivals[t, 0]
            queue[1] += arrivals[t, 1]
            total_wait += queue[0] + queue[1]
            if keep_history:
                history.append((t, queue[0], queue[1], -1))
            t += 1

        phase = other

    avg_wait = total_wait / max(total_cars, 1)
    result = {
        "avg_wait": avg_wait,
        "max_queue": max(h[1] + h[2] for h in history) if keep_history else None,
        "left_in_queue": queue[0] + queue[1],
        "greens": greens,
        "history": np.array(history) if keep_history else None,
    }
    return result


def fixed_time_controller(green=30):
    # normal traffic light, same green time always
    def ctrl(q_green, q_red):
        return green
    return ctrl
