# fuzzy_controller.py
# Mamdani fuzzy controller for the traffic light (Lecture 3 + Lecture 4)
#
# Inputs:
#   q_green : number of cars waiting in the direction that will get green now (0 - 40)
#   q_red   : number of cars waiting in the other direction (0 - 40)
# Output:
#   green   : green time in seconds (10 - 60)
#
# Every variable has 3 linguistic values: Low / Medium / High (or Short / Medium / Long)
# We use left-shouldered, triangular and right-shouldered MFs like in the lecture.

import numpy as np

Q_MAX = 40
G_MIN, G_MAX = 10, 60
G_UNIVERSE = np.arange(G_MIN, G_MAX + 0.5, 0.5)   # output universe for COG

# parameters of the membership functions (this is what the GA will tune later)
#  [a1, b1,  a2, b2,  s, m, l]
#   a, b -> for each input: Medium peak at a, High becomes 1 at b
#   s, m, l -> peaks of Short, Medium, Long green time
DEFAULT_PARAMS = [10, 20, 10, 20, 15, 30, 50]


# ---------- membership functions ----------
def left_shoulder(x, a, b):
    # 1 before a, goes down to 0 at b
    if x <= a:
        return 1.0
    if x >= b:
        return 0.0
    return (b - x) / (b - a)


def right_shoulder(x, a, b):
    # 0 before a, goes up to 1 at b
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    return (x - a) / (b - a)


def triangle(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def fuzzify_queue(q, a, b):
    # returns degree of Low, Medium, High
    low = left_shoulder(q, 0, a)
    med = triangle(q, 0, a, b)
    high = right_shoulder(q, a, b)
    return {"L": low, "M": med, "H": high}


def output_sets(s, m, l):
    # MFs of the output over the whole universe (arrays)
    short = np.array([left_shoulder(x, s, m) for x in G_UNIVERSE])
    medium = np.array([triangle(x, s, m, l) for x in G_UNIVERSE])
    long_ = np.array([right_shoulder(x, m, l) for x in G_UNIVERSE])
    return {"S": short, "M": medium, "L": long_}


# ---------- rule base ----------
# IF q_green is X AND q_red is Y THEN green is Z
RULES = [
    ("L", "L", "S"),
    ("L", "M", "S"),
    ("L", "H", "S"),
    ("M", "L", "M"),
    ("M", "M", "M"),
    ("M", "H", "S"),
    ("H", "L", "L"),
    ("H", "M", "L"),
    ("H", "H", "M"),
]


class FuzzyTrafficController:
    def __init__(self, params=None):
        if params is None:
            params = DEFAULT_PARAMS
        self.params = list(params)
        a1, b1, a2, b2, s, m, l = self.params
        self.out = output_sets(s, m, l)   # compute once, they don't change

    def infer(self, q_green, q_red, details=False):
        a1, b1, a2, b2, s, m, l = self.params
        q_green = min(q_green, Q_MAX)
        q_red = min(q_red, Q_MAX)

        # step 1: fuzzification
        fg = fuzzify_queue(q_green, a1, b1)
        fr = fuzzify_queue(q_red, a2, b2)

        # step 2: rule evaluation (AND = min) + clipping
        # step 3: aggregation (max)
        agg = np.zeros(len(G_UNIVERSE))
        strengths = []
        for g_term, r_term, out_term in RULES:
            w = min(fg[g_term], fr[r_term])
            strengths.append(w)
            if w > 0:
                clipped = np.minimum(self.out[out_term], w)
                agg = np.maximum(agg, clipped)

        # step 4: defuzzification (center of gravity)
        if agg.sum() == 0:
            green = (G_MIN + G_MAX) / 2
        else:
            green = np.sum(agg * G_UNIVERSE) / np.sum(agg)

        if details:
            return green, fg, fr, strengths, agg
        return green

    def __call__(self, q_green, q_red):
        return self.infer(q_green, q_red)
