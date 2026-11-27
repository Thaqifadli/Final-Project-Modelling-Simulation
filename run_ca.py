"""
run_ca.py - run ONLY the hybrid ABM + Cellular Automata model (sim_ca.py).

    python run_ca.py

Intelligence lives in the environment: scent, frontier and victim-signal
cellular automata that drones read and write (stigmergy).
Press L to cycle which CA layer is shown on the map.
"""
from main import App

if __name__ == "__main__":
    App(model="CA", locked=True).run()
