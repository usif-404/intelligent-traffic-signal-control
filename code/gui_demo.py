# gui_demo.py
# Window demo with animation of the intersection (tkinter, comes with python)
#  - choose the controller (fixed / fuzzy / fuzzy + GA) and the traffic seed
#  - watch the cars and the lights, live numbers on the right
#  - fuzzy calculator: move the sliders and see the green time
#  - compare button runs the 3 controllers on the same traffic

import os
import math
import random
import tkinter as tk
from tkinter import ttk
import numpy as np

from traffic_sim import make_arrivals, simulate, fixed_time_controller, SIM_TIME, SAT_FLOW, YELLOW
from fuzzy_controller import FuzzyTrafficController, DEFAULT_PARAMS

HERE = os.path.dirname(os.path.abspath(__file__))
BEST_FILE = os.path.join(HERE, "results", "best_params.npy")
BEST = np.load(BEST_FILE) if os.path.exists(BEST_FILE) else DEFAULT_PARAMS

# colors
BG = "#F4F6FA"
ROAD = "#3B3F47"
GRASS = "#9CCB86"
LINE = "#E9E9E9"
CAR_COLORS = ["#E4572E", "#4C8BF5", "#F3A712", "#29BF12", "#A846A0", "#00A6A6", "#FF6F91"]

# drawing sizes
SIZE = 660
C = SIZE // 2
ROAD_W = 110
STOP = C - ROAD_W // 2 - 6
NS_LANE_X = C - ROAD_W // 4      # southbound lane
EW_LANE_Y = C + ROAD_W // 4      # eastbound lane
CAR_L, CAR_W, GAP = 20, 12, 6
MAX_DRAW = 10                    # cars drawn in each queue, rest shown as +N


def make_controller(name):
    if name == "Fixed time (30 s)":
        return fixed_time_controller(30)
    if name == "Fuzzy":
        return FuzzyTrafficController(DEFAULT_PARAMS)
    return FuzzyTrafficController(BEST)


class Intersection:
    # same logic as simulate() in traffic_sim.py but one second at a time
    def __init__(self, controller, arrivals):
        self.ctrl = controller
        self.arr = arrivals
        self.t = 0
        self.queue = [0.0, 0.0]
        self.phase = 0
        self.state = "green"       # "green" or "yellow"
        self.left = 0              # seconds left in the current state
        self.green_time = 0
        self.total_wait = 0.0
        self.arrived = 0
        self.passed = [0.0, 0.0]
        self.new_phase()

    def new_phase(self):
        other = 1 - self.phase
        self.green_time = int(round(self.ctrl(self.queue[self.phase], self.queue[other])))
        self.state = "green"
        self.left = self.green_time

    def step(self):
        # returns list of directions where a car just went through
        if self.t >= SIM_TIME:
            return []
        went = []
        self.queue[0] += self.arr[self.t, 0]
        self.queue[1] += self.arr[self.t, 1]
        self.arrived += int(self.arr[self.t].sum())
        if self.state == "green":
            before = self.queue[self.phase]
            self.queue[self.phase] = max(0.0, self.queue[self.phase] - SAT_FLOW)
            old = self.passed[self.phase]
            self.passed[self.phase] += before - self.queue[self.phase]
            if int(self.passed[self.phase]) > int(old):
                went.append(self.phase)
        self.total_wait += self.queue[0] + self.queue[1]
        self.t += 1
        self.left -= 1
        if self.left <= 0:
            if self.state == "green":
                self.state = "yellow"
                self.left = YELLOW
            else:
                self.phase = 1 - self.phase
                self.new_phase()
        return went

    def avg_wait(self):
        return self.total_wait / max(self.arrived, 1)


class App:
    def __init__(self, root):
        self.root = root
        root.title("Intelligent Traffic Signal - Fuzzy + GA demo")
        root.configure(bg=BG)
        root.resizable(False, False)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=BG, font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 15))
        style.configure("Big.TLabel", font=("Segoe UI Semibold", 20), foreground="#1E5EFF")
        style.configure("Small.TLabel", foreground="#6B7280")
        style.configure("Card.TLabelframe", background=BG)
        style.configure("Card.TLabelframe.Label", font=("Segoe UI Semibold", 10), background=BG)

        self.canvas = tk.Canvas(root, width=SIZE, height=SIZE, bg=GRASS, highlightthickness=0)
        self.canvas.grid(row=0, column=0, rowspan=2, padx=14, pady=14)

        side = ttk.Frame(root)
        side.grid(row=0, column=1, sticky="n", padx=(0, 14), pady=14)

        ttk.Label(side, text="Traffic Signal Control", style="Title.TLabel").pack(anchor="w")
        ttk.Label(side, text="Fuzzy logic + Genetic Algorithm", style="Small.TLabel").pack(anchor="w", pady=(0, 8))

        # settings
        box = ttk.LabelFrame(side, text=" Settings ", style="Card.TLabelframe", padding=8)
        box.pack(fill="x")
        ttk.Label(box, text="Controller").grid(row=0, column=0, sticky="w")
        self.ctrl_var = tk.StringVar(value="Fuzzy + GA")
        ttk.Combobox(box, textvariable=self.ctrl_var, state="readonly", width=17,
                     values=["Fixed time (30 s)", "Fuzzy", "Fuzzy + GA"]).grid(row=0, column=1, pady=2)
        ttk.Label(box, text="Traffic seed").grid(row=1, column=0, sticky="w")
        self.seed_var = tk.StringVar(value="10")
        ttk.Entry(box, textvariable=self.seed_var, width=19).grid(row=1, column=1, pady=2)
        ttk.Label(box, text="Speed").grid(row=2, column=0, sticky="w")
        self.speed = tk.IntVar(value=10)
        ttk.Scale(box, from_=1, to=60, variable=self.speed, orient="horizontal", length=140).grid(row=2, column=1, pady=2)

        btns = ttk.Frame(side)
        btns.pack(fill="x", pady=8)
        self.start_btn = ttk.Button(btns, text="Start", command=self.toggle)
        self.start_btn.pack(side="left", expand=True, fill="x")
        ttk.Button(btns, text="Reset", command=self.reset).pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(btns, text="Compare all 3", command=self.compare).pack(side="left", expand=True, fill="x")

        # live numbers
        live = ttk.LabelFrame(side, text=" Live ", style="Card.TLabelframe", padding=8)
        live.pack(fill="x")
        self.lbl = {}
        for i, (k, name) in enumerate([("time", "Time"), ("phase", "Green for"), ("green", "Green time"),
                                       ("qns", "Queue N-S"), ("qew", "Queue E-W"), ("cars", "Cars arrived")]):
            ttk.Label(live, text=name).grid(row=i, column=0, sticky="w")
            self.lbl[k] = ttk.Label(live, text="-", font=("Segoe UI Semibold", 10))
            self.lbl[k].grid(row=i, column=1, sticky="e", padx=(30, 0))
        ttk.Label(live, text="Avg waiting time").grid(row=6, column=0, sticky="w", pady=(6, 0))
        self.lbl["wait"] = ttk.Label(live, text="0.0 s", style="Big.TLabel")
        self.lbl["wait"].grid(row=7, column=0, columnspan=2, sticky="w")

        self.chart = tk.Canvas(side, width=250, height=90, bg="white", highlightthickness=1,
                               highlightbackground="#D9DEE7")
        self.chart.pack(pady=(8, 0))

        # fuzzy calculator under the canvas
        calc = ttk.LabelFrame(root, text=" Fuzzy calculator (GA tuned) ", style="Card.TLabelframe", padding=8)
        calc.grid(row=1, column=1, sticky="sew", padx=(0, 14), pady=(0, 14))
        self.qg = tk.IntVar(value=18)
        self.qr = tk.IntVar(value=6)
        ttk.Label(calc, text="Cars on green side").grid(row=0, column=0, sticky="w")
        ttk.Scale(calc, from_=0, to=40, variable=self.qg, command=self.calc, length=120).grid(row=0, column=1)
        ttk.Label(calc, text="Cars on red side").grid(row=1, column=0, sticky="w")
        ttk.Scale(calc, from_=0, to=40, variable=self.qr, command=self.calc, length=120).grid(row=1, column=1)
        self.calc_lbl = ttk.Label(calc, text="", font=("Segoe UI Semibold", 11))
        self.calc_lbl.grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.calc_ctrl = FuzzyTrafficController(BEST)
        self.calc()

        self.running = False
        self.moving = []          # cars driving through the junction
        self.colors = [[], []]    # colors of waiting cars
        self.reset()

    # ---------- simulation control ----------
    def reset(self):
        self.running = False
        self.start_btn.config(text="Start")
        try:
            seed = int(self.seed_var.get())
        except ValueError:
            seed = 10
            self.seed_var.set("10")
        self.arrivals = make_arrivals(seed)
        self.sim = Intersection(make_controller(self.ctrl_var.get()), self.arrivals)
        self.moving = []
        self.colors = [[], []]
        self.hist = []
        self.acc = 0.0
        self.draw()

    def toggle(self):
        if self.sim.t >= SIM_TIME:
            self.reset()
        self.running = not self.running
        self.start_btn.config(text="Pause" if self.running else "Start")
        if self.running:
            self.loop()

    def loop(self):
        if not self.running:
            return
        # 25 frames per second, speed = simulated seconds per real second
        self.acc += self.speed.get() / 25.0
        while self.acc >= 1 and self.sim.t < SIM_TIME:
            self.acc -= 1
            for d in self.sim.step():
                self.car_goes(d)
            if self.sim.t % 10 == 0:
                self.hist.append(self.sim.queue[0] + self.sim.queue[1])
        for m in self.moving:
            m[1] += 9
        self.moving = [m for m in self.moving if m[1] < SIZE + 40]
        self.draw()
        if self.sim.t >= SIM_TIME:
            self.running = False
            self.start_btn.config(text="Start")
            return
        self.root.after(40, self.loop)

    def car_goes(self, d):
        col = self.colors[d].pop(0) if self.colors[d] else random.choice(CAR_COLORS)
        self.moving.append([d, STOP - 4, col])

    # ---------- drawing ----------
    def light(self, x, y, color_on, horizontal=False):
        cv = self.canvas
        w, h = (54, 20) if horizontal else (20, 54)
        cv.create_rectangle(x, y, x + w, y + h, fill="#1F2329", outline="")
        for i, col in enumerate(["#FF3B30", "#FFCC00", "#34C759"]):
            cx = x + 10 + i * 17 if horizontal else x + 10
            cy = y + 10 if horizontal else y + 10 + i * 17
            fill = col if col == color_on else "#4A4F57"
            cv.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, fill=fill, outline="")

    def car(self, x, y, col, vertical):
        if vertical:
            self.canvas.create_rectangle(x - CAR_W / 2, y - CAR_L / 2, x + CAR_W / 2, y + CAR_L / 2,
                                         fill=col, outline="#222", width=1)
        else:
            self.canvas.create_rectangle(x - CAR_L / 2, y - CAR_W / 2, x + CAR_L / 2, y + CAR_W / 2,
                                         fill=col, outline="#222", width=1)

    def draw(self):
        cv = self.canvas
        cv.delete("all")
        s = self.sim
        # roads
        cv.create_rectangle(C - ROAD_W / 2, 0, C + ROAD_W / 2, SIZE, fill=ROAD, outline="")
        cv.create_rectangle(0, C - ROAD_W / 2, SIZE, C + ROAD_W / 2, fill=ROAD, outline="")
        for y in range(0, SIZE, 26):
            if abs(y - C) > ROAD_W / 2 + 10:
                cv.create_line(C, y, C, y + 13, fill=LINE, width=2)
                cv.create_line(y, C, y + 13, C, fill=LINE, width=2)
        cv.create_line(C - ROAD_W / 2, STOP, C, STOP, fill="white", width=4)
        cv.create_line(STOP, C, STOP, C + ROAD_W / 2, fill="white", width=4)

        # lights
        def col(d):
            if s.phase != d:
                return "#FF3B30"
            return "#34C759" if s.state == "green" else "#FFCC00"
        self.light(C - ROAD_W / 2 - 34, STOP - 62, col(0))
        self.light(STOP - 62, C + ROAD_W / 2 + 12, col(1), horizontal=True)
        cv.create_text(C - ROAD_W / 2 - 24, STOP - 72, text="N-S", font=("Segoe UI Semibold", 9))
        cv.create_text(STOP - 88, C + ROAD_W / 2 + 22, text="E-W", font=("Segoe UI Semibold", 9))

        # waiting cars
        for d in range(2):
            n = math.ceil(s.queue[d] - 1e-9)
            while len(self.colors[d]) < n:
                self.colors[d].append(random.choice(CAR_COLORS))
            for i in range(min(n, MAX_DRAW)):
                off = STOP - 6 - CAR_L / 2 - i * (CAR_L + GAP)
                if d == 0:
                    self.car(NS_LANE_X, off, self.colors[d][i], True)
                else:
                    self.car(off, EW_LANE_Y, self.colors[d][i], False)
            if n > MAX_DRAW:
                if d == 0:
                    cv.create_text(C - ROAD_W / 2 - 22, 16, text=f"+{n - MAX_DRAW}", font=("Segoe UI Semibold", 11))
                else:
                    cv.create_text(20, C + ROAD_W / 2 + 14, text=f"+{n - MAX_DRAW}", font=("Segoe UI Semibold", 11))

        # cars going through
        for d, pos, c in self.moving:
            if d == 0:
                self.car(NS_LANE_X, pos, c, True)
            else:
                self.car(pos, EW_LANE_Y, c, False)

        # info box on the canvas
        if s.state == "green":
            txt = f"{'N-S' if s.phase == 0 else 'E-W'} green: {s.left} s left (of {s.green_time} s)"
        else:
            txt = "yellow"
        cv.create_rectangle(SIZE - 250, SIZE - 46, SIZE - 10, SIZE - 10, fill="white", outline="")
        cv.create_text(SIZE - 130, SIZE - 28, text=txt, font=("Segoe UI", 10))

        # side numbers
        self.lbl["time"].config(text=f"{s.t // 60:02d}:{s.t % 60:02d} / 60:00")
        self.lbl["phase"].config(text="North-South" if s.phase == 0 else "East-West")
        self.lbl["green"].config(text=f"{s.green_time} s")
        self.lbl["qns"].config(text=f"{math.ceil(s.queue[0] - 1e-9)} cars")
        self.lbl["qew"].config(text=f"{math.ceil(s.queue[1] - 1e-9)} cars")
        self.lbl["cars"].config(text=str(s.arrived))
        self.lbl["wait"].config(text=f"{s.avg_wait():.1f} s")
        self.draw_chart()

    def draw_chart(self):
        ch = self.chart
        ch.delete("all")
        ch.create_text(6, 8, text="total queue", anchor="w", fill="#6B7280", font=("Segoe UI", 8))
        if len(self.hist) < 2:
            return
        w, h, top = 250, 90, 40
        pts = []
        for i, q in enumerate(self.hist):
            x = 4 + (w - 8) * i / (SIM_TIME / 10)
            y = h - 4 - (h - 20) * min(q, top) / top
            pts += [x, y]
        ch.create_line(*pts, fill="#1E5EFF", width=2)

    # ---------- extra ----------
    def calc(self, _=None):
        g = self.calc_ctrl(self.qg.get(), self.qr.get())
        self.calc_lbl.config(text=f"{self.qg.get()} / {self.qr.get()} cars  ->  green = {g:.1f} s")

    def compare(self):
        win = tk.Toplevel(self.root)
        win.title("Compare controllers")
        win.configure(bg="white")
        try:
            seed = int(self.seed_var.get())
        except ValueError:
            seed = 10
        arr = make_arrivals(seed)
        names = ["Fixed time (30 s)", "Fuzzy", "Fuzzy + GA"]
        waits = [simulate(make_controller(n), arr)["avg_wait"] for n in names]
        cv = tk.Canvas(win, width=420, height=260, bg="white", highlightthickness=0)
        cv.pack(padx=10, pady=10)
        cv.create_text(210, 18, text=f"Average waiting time (seed {seed})", font=("Segoe UI Semibold", 12))
        top = max(waits) * 1.15
        cols = ["#9CA3AF", "#4C8BF5", "#22C55E"]
        for i, (n, w) in enumerate(zip(names, waits)):
            x = 50 + i * 125
            hgt = 170 * w / top
            cv.create_rectangle(x, 225 - hgt, x + 80, 225, fill=cols[i], outline="")
            cv.create_text(x + 40, 215 - hgt, text=f"{w:.1f} s", font=("Segoe UI Semibold", 11))
            cv.create_text(x + 40, 242, text=n, font=("Segoe UI", 9))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
