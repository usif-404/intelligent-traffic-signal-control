Intelligent Traffic Signal Control (Fuzzy Logic + GA)
EED471 Computational Intelligence - Term Project

Needs: Python 3, numpy, matplotlib (tkinter comes with python)
    pip install numpy matplotlib

Files
    traffic_sim.py        intersection simulation + fixed time light
    fuzzy_controller.py   Mamdani fuzzy controller (MFs, 9 rules, COG)
    ga_tuning.py          genetic algorithm that tunes the MFs
    main.py               runs everything, saves plots and results in results/
    gui_demo.py           window demo with animation (for the live demo)
    demo.py               text version of the demo

How to run
    python main.py        (takes about 1 minute)
    python gui_demo.py    (live demo window)
    python demo.py        (text version)
