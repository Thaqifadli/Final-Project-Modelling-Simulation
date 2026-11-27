"""
run_abm.py - run ONLY the Agent-Based Model (sim.py).

    python run_abm.py

Intelligence lives inside the drones: private memory, radio sharing and a
SEARCH -> INVESTIGATE -> RETURN -> CHARGING state machine.
"""
from main import App

if __name__ == "__main__":
    App(model="ABM", locked=True).run()
