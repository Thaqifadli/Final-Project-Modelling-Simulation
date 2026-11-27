"""
sim_ca.py - Drone Swarm SAR : HYBRID ABM + CELLULAR AUTOMATA version
(Python port of "Drone_Swarm_Rescue (CA).nlogox")

Drones here have NO private memory and do NOT talk to each other. Instead,
intelligence lives in the ENVIRONMENT: three cellular-automaton layers that
update every tick with neighbour rules (synchronously), and drones steer by
reading them. This indirect coordination is called STIGMERGY.

  CA 1  Coverage scent  - drones deposit scent where they scan; it DIFFUSES to
                          the 8 neighbours and DECAYS.   Drones avoid high scent.
  CA 2  Search frontier - an open, unswept cell becomes FRONTIER if any of its
                          8 Moore neighbours has been swept. Drones are pulled
                          toward frontier cells.
  CA 3  Victim signal   - undiscovered survivors emit a signal that spreads
                          through open ground and is absorbed by buildings.
                          Drones climb the signal gradient.

The shared realism module (survivors, imperfect sensor, rescue teams, battery,
failures, metrics) is INHERITED unchanged from sim.py, so the only difference
between the two models is how drones decide where to fly (fair comparison).
"""
from __future__ import annotations

import math

import numpy as np

from sim import MIN, MAX, W, Simulation, dist, nl_round, to_heading

CA_DEFAULTS = dict(
    ca_active=True,          # False = CA layers off (drones just wander)
    scent_diffusion=0.2,     # share of scent passed to neighbours each tick (0-1)
    scent_decay=0.25,        # scent lost per tick
    scent_deposit=20.0,      # scent left on every scanned cell
    scent_weight=1.5,        # strength of avoiding recently swept ground
    frontier_range=8.0,      # radius within which a drone senses frontier cells
    frontier_weight=1.0,     # strength of the pull toward the frontier
    signal_strength=10.0,    # signal emitted by each undiscovered survivor
    signal_diffusion=0.5,    # share of signal that mixes with neighbours (0-1)
    signal_decay=0.93,       # multiplier per tick (< 1, signal fades)
    signal_threshold=0.05,   # weakest signal a drone can sense
    signal_weight=1.2,       # strength of climbing the signal gradient
    home_weight=2.5,         # pull toward base when returning
    # ABM-only behaviours are switched off so they can't leak into this model
    memory_active=False, comm_active=False, hotspots_active=False, adaptive_calls=False,
)

# the 8 Moore-neighbour offsets
MOORE = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def moore_sum(a):
    """For every cell, the sum of its 8 neighbours (cells outside the world count as 0)."""
    p = np.pad(a, 1)
    return sum(p[1 + dx:1 + dx + W, 1 + dy:1 + dy + W] for dx, dy in MOORE)


# how many neighbours each cell really has (8 inside, 5 on an edge, 3 in a corner)
NBR_COUNT = moore_sum(np.ones((W, W)))


class CASimulation(Simulation):
    model_name = "CA"

    def __init__(self, params: dict | None = None, seed: int = 42):
        merged = dict(CA_DEFAULTS)
        if params:
            merged.update(params)
        # the ABM-only switches always stay off in this model
        merged.update(memory_active=False, comm_active=False, hotspots_active=False, adaptive_calls=False)
        super().__init__(merged, seed)

    # ------------------------------------------------------------------ setup
    def setup_map(self):
        super().setup_map()
        self.obst = np.array(self.obstacle, dtype=bool)          # [x - MIN, y - MIN]
        self.visited = np.zeros((W, W), dtype=bool)              # numpy so CA rules can use it
        self.last_scan = np.full((W, W), -9999, dtype=np.int64)
        self.scent = np.zeros((W, W))                            # CA 1 state
        self.frontier = np.zeros((W, W), dtype=bool)             # CA 2 state
        self.signal = np.zeros((W, W))                           # CA 3 state
        self.m["frontier_count"] = 0

    # survivors don't phone for help in the CA version
    def survivors_call_for_help(self):
        pass

    # ======================================================== DRONE STATE MACHINE
    # SEARCH -> RETURN (low battery) -> CHARGING -> SEARCH   (no INVESTIGATE state)
    def drone_step(self, d):
        p = self.p
        if d.status == "dead":
            return
        if d.status == "charging":
            d.battery = min(p["INITIAL_BATTERY"], d.battery + p["charge_rate"])
            if d.battery >= p["INITIAL_BATTERY"]:
                d.status = "search"
                self.log("launch", f"{d.name} fully charged - relaunching", drone=d.id)
            return
        if self.rng.random() < p["failure_chance"]:
            self.m["drone_failures"] += 1
            self.crash(d, "random breakdown")
            return
        if d.status == "search" and d.battery <= self.battery_needed_to_get_home(d):
            d.status = "return"
            self.log("return", f"{d.name} low battery - returning to base", drone=d.id)

        self.move_drone(d)
        self.perform_scan(d)
        d.battery -= 1

        if d.status == "return" and dist(d.x, d.y, *self.base) < 2:
            d.status = "charging"
            self.log("charge", f"{d.name} landed - charging", drone=d.id)
        if d.battery <= 0 and d.status != "charging":
            self.crash(d, "battery depleted")

    # ======================================================== MOVEMENT (reads the CA)
    def window(self, mx, my, r):
        """Cells around (mx, my) within a square of half-size r, plus their distances."""
        k = math.ceil(r)
        rx, ry = nl_round(mx), nl_round(my)
        x0, x1 = max(MIN, rx - k), min(MAX, rx + k)
        y0, y1 = max(MIN, ry - k), min(MAX, ry + k)
        X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1), indexing="ij")
        D = np.hypot(X - mx, Y - my)
        sl = (slice(x0 - MIN, x1 - MIN + 1), slice(y0 - MIN, y1 - MIN + 1))
        return X, Y, D, sl

    def move_drone(self, d):
        p = self.p
        # 1. correlated random turn
        d.heading = (d.heading + self.rng.gauss(0, math.degrees(p["TURN_NOISE"]))) % 360
        h = math.radians(d.heading)
        vx, vy = math.sin(h), math.cos(h)
        mx, my = d.x, d.y

        # 2. building obstacle repulsion
        ox, oy = self.obstacle_push(mx, my)
        vx += 2 * ox
        vy += 2 * oy

        # 3. swarm peer repulsion (boids dispersal)
        if p["REPULSION_ACTIVE"]:
            px = py = 0.0
            for o in self.drones:
                if o is d or o.status not in ("search", "return"):
                    continue
                pd = dist(mx, my, o.x, o.y)
                if 0 < pd <= p["REPULSION_RANGE"]:
                    decay = 1 - pd / p["REPULSION_RANGE"]
                    px += ((mx - o.x) / pd) * decay
                    py += ((my - o.y) / pd) * decay
            vx += p["REPULSION_WEIGHT"] * px
            vy += p["REPULSION_WEIGHT"] * py

        # 4. CA-driven steering (stigmergy: drones read the environment)
        if p["ca_active"] and d.status == "search":
            # 4a. CA 1 - steer away from recently swept ground (high scent)
            r = p["DETECTION_RADIUS"] + 2
            X, Y, D, sl = self.window(mx, my, r)
            S = self.scent[sl]
            mask = (D <= r) & (D > 0) & (S > 0) & ~self.obst[sl]
            if mask.any():
                sx = np.sum((mx - X[mask]) / D[mask] * S[mask])
                sy = np.sum((my - Y[mask]) / D[mask] * S[mask])
                sm = math.hypot(sx, sy)
                if sm > 0:
                    vx += p["scent_weight"] * sx / sm
                    vy += p["scent_weight"] * sy / sm

            # 4b. CA 2 - steer toward frontier cells (closer cells pull harder)
            r = p["frontier_range"]
            X, Y, D, sl = self.window(mx, my, r)
            mask = (D <= r) & (D > 0) & self.frontier[sl]
            if mask.any():
                fx = np.sum((X[mask] - mx) / D[mask] / D[mask])
                fy = np.sum((Y[mask] - my) / D[mask] / D[mask])
                fm = math.hypot(fx, fy)
                if fm > 0:
                    vx += p["frontier_weight"] * fx / fm
                    vy += p["frontier_weight"] * fy / fm

            # 4c. CA 3 - climb the victim-signal gradient toward survivors
            hx, hy = self.cell_at(mx, my)
            here = self.signal[hx - MIN, hy - MIN]
            best, best_sig = None, -1.0
            for ddx, ddy in MOORE:
                nx, ny = hx + ddx, hy + ddy
                if MIN <= nx <= MAX and MIN <= ny <= MAX and not self.obst[nx - MIN, ny - MIN]:
                    sig = self.signal[nx - MIN, ny - MIN]
                    if sig > best_sig:
                        best, best_sig = (nx, ny), sig
            if best and best_sig > p["signal_threshold"] and best_sig > here:
                bd = dist(mx, my, *best)
                if bd > 0:
                    vx += p["signal_weight"] * (best[0] - mx) / bd
                    vy += p["signal_weight"] * (best[1] - my) / bd

        # 4d. low battery: head home to the charging base
        if d.status == "return":
            hd = dist(mx, my, *self.base)
            if hd > 0:
                vx += p["home_weight"] * (self.base[0] - mx) / hd
                vy += p["home_weight"] * (self.base[1] - my) / hd

        if vx or vy:
            d.heading = to_heading(vx, vy)
        self.advance(d)                     # 5. hard collision prevention + move (shared)

    # ======================================================== SCANNING (writes to the CA)
    def perform_scan(self, d):
        p, m = self.p, self.m
        R = p["DETECTION_RADIUS"]
        X, Y, D, sl = self.window(d.x, d.y, R)
        scanned = (D <= R) & ~self.obst[sl]
        vis = self.visited[sl]
        last = self.last_scan[sl]
        m["repeat_scans"] += int(np.sum(scanned & vis & (self.tick - last > 30)))
        m["new_scans"] += int(np.sum(scanned & ~vis))
        vis[scanned] = True                       # views into the big arrays
        last[scanned] = self.tick
        self.scent[sl][scanned] = p["scent_deposit"]   # drones WRITE to CA 1
        self.detect_survivors(d)                  # imperfect sensor (shared module)

    # ======================================================== CELLULAR AUTOMATA
    def update_environment(self):
        if self.p["ca_active"]:
            self.update_signal_ca()
            self.update_frontier_ca()
        self.update_scent_ca()

    def update_scent_ca(self):
        """CA 1: each cell shares a fraction of its scent with its 8 neighbours
        (like NetLogo's DIFFUSE), buildings absorb it, then every cell decays."""
        p = self.p
        s = self.scent
        if p["ca_active"]:
            give = p["scent_diffusion"] * s / 8           # amount sent to EACH neighbour
            s = s - give * NBR_COUNT + moore_sum(give)    # shares for missing (off-map) neighbours stay home
            s[self.obst] = 0
        s = np.where(s > 0, s - p["scent_decay"], 0.0)
        s[s < 0] = 0
        self.scent = s

    def update_frontier_ca(self):
        """CA 2: open, unswept cell -> FRONTIER if any Moore neighbour is swept.
        All cells compute from the current grid, then switch together (synchronous)."""
        any_swept = moore_sum(self.visited.astype(np.int8)) > 0
        self.frontier = ~self.obst & ~self.visited & any_swept
        self.m["frontier_count"] = int(self.frontier.sum())

    def update_signal_ca(self):
        """CA 3: next = decay * ((1 - D) * own + D * mean of 8 neighbours).
        Undiscovered survivors are sources; buildings stay at 0 and block it."""
        p = self.p
        sig = self.signal
        for s in self.survivors:
            if s.state == "waiting":
                sig[s.x - MIN, s.y - MIN] = p["signal_strength"]
        mean = moore_sum(sig) / NBR_COUNT
        nxt = p["signal_decay"] * ((1 - p["signal_diffusion"]) * sig + p["signal_diffusion"] * mean)
        self.signal = np.where(self.obst, sig, nxt)

    # ======================================================== METRICS
    def coverage_now(self):
        open_cells = ~self.obst
        return float(self.visited[open_cells].mean() * 100)

    def update_metrics(self):
        super().update_metrics()
        self.m["avg_knowledge"] = 0.0      # CA drones keep no memory


if __name__ == "__main__":
    sim = CASimulation(seed=1).run()
    print(sim.status, "at tick", sim.tick)
    print({k: round(v, 1) if isinstance(v, float) else v for k, v in sim.m.items()})
