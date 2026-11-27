# Drone Swarm SAR – ABM vs Cellular Automata (Python + Pygame)

Python versions of both NetLogo drone swarm search-and-rescue models, with a
realistic top-down city view and an experiment runner for data analysis.

| Model | File | Where the intelligence lives |
|---|---|---|
| **ABM** | `sim.py` | Inside each drone: private memory, radio sharing, state machine with INVESTIGATE |
| **CA** (hybrid ABM + CA) | `sim_ca.py` | In the environment: 3 cellular-automaton layers that drones read (stigmergy) |

Both models share the same city, survivors, imperfect sensor, rescue teams,
battery and failures. `sim_ca.py` *inherits* that module from `sim.py`, so the
only difference is how drones decide where to fly. That keeps the comparison fair.

## Setup in VS Code

1. Install Python 3.10+ and the VS Code **Python** extension.
2. Open this folder in VS Code (**File → Open Folder**).
3. In a terminal: `pip install -r requirements.txt`
4. Press **F5** and pick a configuration, or use the terminal:

| Command | What opens |
|---|---|
| `python run_abm.py` | **ABM only** (model switch hidden) |
| `python run_ca.py` | **CA only** (model switch hidden) |
| `python main.py` | Both: press **M** to switch between ABM and CA |

## Controls

| Key / mouse | What it does |
|---|---|
| Space | Play / pause |
| S | Step one tick |
| R | Reset |
| + / − | Faster / slower |
| **M** (or the ABM/CA badge) | Switch model |
| **L** | Cycle the CA layer shown: all / scent / frontier / signal / off |
| 1–8 or click a drone | ABM: show its private memory · CA: select it |
| Esc | Clear selection |
| P | Save a screenshot to `screenshots/` |

## The three CA layers (`sim_ca.py`)

All three update **synchronously** every tick with Moore-neighbourhood (8-neighbour) rules:

- **CA 1 – Coverage scent** (orange): drones leave scent on cells they scan. Each tick every cell gives `scent_diffusion` of its scent to its neighbours (like NetLogo `diffuse`), buildings absorb it, and it decays. Drones **steer away** from high scent.
- **CA 2 – Search frontier** (green): an open, unswept cell becomes frontier if any neighbour is swept. Drones are **pulled toward** frontier cells.
- **CA 3 – Victim signal** (pink): undiscovered survivors emit a signal. `next = decay × ((1 − D) × own + D × mean of neighbours)`. Buildings block it. Drones **climb the gradient**.

## Experiments (like BehaviorSpace)

```
python experiment.py                # all 3 experiments, 20 runs per setting (~10 min)
python experiment.py --exp drones   # just one: drones | radio | failures
python experiment.py --runs 5       # quick test
```

| # | Experiment | What changes | Models | Main measures |
|---|---|---|---|---|
| 1 | `drones` | 2 / 4 / 6 / 8 drones | ABM vs CA | ticks to sweep 90%, ticks until all found |
| 2 | `radio` | ABM radio range off / 5 / 10 / 20 | ABM (CA as reference line) | ticks to sweep 90%, redundant search |
| 3 | `failures` | breakdown chance 0 / 0.0005 / 0.001 | ABM vs CA | survivors rescued, % missions where all drones were lost |

Each experiment changes ONE thing and uses the same seeds (1..runs) for every setting.
Output goes to `results/`: `<exp>_runs.csv` (one row per run), `<exp>_summary.csv` and `<exp>.png`.
Error bars show the standard error of the mean.

## Notes vs the NetLogo files

- Both Python models use a 65×65 world (−32…32). The NetLogo CA file's view is
  set to −50…50, which spreads the same buildings over a bigger map. To match
  exactly, set the NetLogo world to −32…32.
- The Interface sliders (drones, speed, sensor radius, battery and so on) use the same
  values in both Python models. They are in `DEFAULTS` at the top of `sim.py`; CA
  parameters are in `CA_DEFAULTS` in `sim_ca.py`.
