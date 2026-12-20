# ga_tuning.py
# Genetic Algorithm to tune the membership functions of the fuzzy controller (Lecture 2)
#
# chromosome = 7 real numbers [a1, b1, a2, b2, s, m, l]
# fitness    = 1 / (average waiting time)   -> less waiting = better
# selection  = roulette wheel + elitism (best 2 go directly to next generation)
# crossover  = single point
# mutation   = add small random noise to a gene

import numpy as np
from fuzzy_controller import FuzzyTrafficController, Q_MAX, G_MIN, G_MAX
from traffic_sim import simulate, make_arrivals

POP_SIZE = 20
GENERATIONS = 30
P_CROSS = 0.8
P_MUT = 0.2
N_ELITE = 2
TRAIN_SEEDS = [1, 2, 3]      # traffic scenarios used for training

# lower and upper limit for every gene
LOW = np.array([2, 5, 2, 5, G_MIN, G_MIN, G_MIN])
HIGH = np.array([Q_MAX - 5, Q_MAX, Q_MAX - 5, Q_MAX, G_MAX, G_MAX, G_MAX])


def repair(ch):
    # make sure the chromosome is legal (feasible):
    # a < b for each input, and s < m < l for the output
    ch = np.clip(ch, LOW, HIGH)
    for i in (0, 2):
        a, b = sorted(ch[i:i + 2])
        if b - a < 2:
            b = a + 2
        ch[i], ch[i + 1] = a, b
    s, m, l = sorted(ch[4:7])
    if m - s < 3:
        m = s + 3
    if l - m < 3:
        l = m + 3
    ch[4:7] = [s, m, l]
    return np.clip(ch, LOW, HIGH)


class GA:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.train_data = [make_arrivals(s) for s in TRAIN_SEEDS]
        self.best_history = []
        self.avg_history = []

    def avg_wait(self, ch):
        ctrl = FuzzyTrafficController(ch)
        waits = [simulate(ctrl, arr)["avg_wait"] for arr in self.train_data]
        return float(np.mean(waits))

    def fitness(self, ch):
        return 1.0 / self.avg_wait(ch)

    def init_population(self):
        pop = []
        for _ in range(POP_SIZE):
            ch = self.rng.uniform(LOW, HIGH)
            pop.append(repair(ch))
        return pop

    def roulette(self, pop, fit):
        probs = fit / fit.sum()
        idx = self.rng.choice(len(pop), p=probs)
        return pop[idx].copy()

    def crossover(self, p1, p2):
        if self.rng.random() < P_CROSS:
            point = self.rng.integers(1, len(p1))
            c1 = np.concatenate([p1[:point], p2[point:]])
            c2 = np.concatenate([p2[:point], p1[point:]])
            return c1, c2
        return p1.copy(), p2.copy()

    def mutate(self, ch):
        for i in range(len(ch)):
            if self.rng.random() < P_MUT:
                ch[i] += self.rng.normal(0, 0.1 * (HIGH[i] - LOW[i]))
        return ch

    def run(self, verbose=True):
        pop = self.init_population()
        fit = np.array([self.fitness(c) for c in pop])

        for gen in range(GENERATIONS):
            best_i = np.argmax(fit)
            self.best_history.append(1 / fit[best_i])       # store as waiting time
            self.avg_history.append(np.mean(1 / fit))
            if verbose:
                print(f"gen {gen:2d}  best wait = {1/fit[best_i]:.2f} s   avg wait = {np.mean(1/fit):.2f} s")

            # termination condition from the lecture: Avg >= 0.99 Max
            if fit.mean() >= 0.99 * fit.max():
                if verbose:
                    print("population converged, stopping")
                break

            # elitism
            order = np.argsort(fit)[::-1]
            new_pop = [pop[i].copy() for i in order[:N_ELITE]]

            while len(new_pop) < POP_SIZE:
                p1 = self.roulette(pop, fit)
                p2 = self.roulette(pop, fit)
                c1, c2 = self.crossover(p1, p2)
                new_pop.append(repair(self.mutate(c1)))
                if len(new_pop) < POP_SIZE:
                    new_pop.append(repair(self.mutate(c2)))

            pop = new_pop
            fit = np.array([self.fitness(c) for c in pop])

        best_i = np.argmax(fit)
        return pop[best_i], 1 / fit[best_i]


if __name__ == "__main__":
    ga = GA(seed=0)
    best, w = ga.run()
    print("best chromosome:", np.round(best, 2))
    print("avg waiting time:", round(w, 2))
