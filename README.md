# Intelligent Traffic Signal Control (Fuzzy Logic + Genetic Algorithm)

Term project for **EED471 Computational Intelligence** (Fall 2026), Future University in Egypt.

A traffic light for a 4-way intersection that decides its own green time from the number of waiting cars.
The controller is a **Mamdani fuzzy system** and its membership functions are tuned with a **Genetic Algorithm**.
Everything is written from scratch in Python (no scikit-fuzzy / DEAP) following the course lectures.

![demo](code/results/gui_demo.png)

## Results

Average waiting time per car on 5 test traffic scenarios (not used in training):

| Controller | Avg wait (s) | vs fixed time |
|---|---|---|
| Fixed time (30 s) | 33.5 | - |
| Fuzzy (hand designed) | 18.6 | 44% less |
| Fuzzy + GA | 15.6 | 53% less |

![results](code/results/comparison.png)

## How it works

- **Simulation** - one intersection, 2 phases (N-S / E-W), 1 hour in 1 s steps, random arrivals with a rush-hour peak.
- **Fuzzy controller** - inputs: queue on the green side and on the red side (Low / Medium / High),
  output: green time 10-60 s (Short / Medium / Long), 9 rules, AND = min, clipping, max aggregation, COG.
- **Genetic algorithm** - 7 real genes (MF parameters), fitness = 1 / avg waiting time,
  roulette wheel + elitism, single point crossover, mutation, repair of illegal chromosomes.

## Run

```
pip install numpy matplotlib
cd code
python main.py        # runs the GA, tests the controllers, saves plots in results/
python gui_demo.py    # animated demo window
python demo.py        # text version of the demo
```

## Files

| | |
|---|---|
| `code/traffic_sim.py` | intersection simulation + fixed time controller |
| `code/fuzzy_controller.py` | Mamdani fuzzy controller |
| `code/ga_tuning.py` | genetic algorithm |
| `code/main.py` | runs everything and makes the plots |
| `code/gui_demo.py` | animated demo (tkinter) |
| `Traffic_Signal_Report.pdf` | technical report |
| `Traffic_Signal_Presentation.pptx` | presentation |

## Team

- Yousef Waleed
- Mohamed Abdallah

Supervised by Prof. Gamal Abdel Shafy Ibrahim Alazab.
