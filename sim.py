"""
sim.py - Autonomous Drone Swarm Search & Rescue : AGENT-BASED MODEL

This file is the MODEL only. It has no graphics: main.py reads the state
and draws it, experiment.py runs it headless for data. Same rules as the
NetLogo version:

  1. Agents with their own state  - battery, status, PRIVATE memory
  2. Autonomous decisions         - drone state machine
                                    SEARCH -> INVESTIGATE -> RETURN -> CHARGING
  3. Private, local knowledge     - each drone remembers the sectors IT has
                                    searched (no shared global map)
  4. Agent-to-agent interaction   - drones in radio range pool memories;
                                    survivors call for help and the nearest
                                    drone that hears it (and has battery) responds
  5. Different agent types        - drones, survivors, ground rescue teams
  6. Emergence                    - swarm coverage from simple local rules

The grid is only a static map plus an observer's coverage counter. Cells have
no update rules (this is NOT a cellular automaton).

Coordinates follow NetLogo: world -32..32, cell centres on integers,
headings are compass degrees (0 = north, 90 = east).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

MIN, MAX = -32, 32
W = MAX - MIN + 1

DEFAULTS = dict(
    # ---- interface parameters ----
    DRONE_COUNT=4,
    SURVIVOR_COUNT=20,
    INITIAL_BATTERY=600,
    DETECTION_RADIUS=4.0,
    SPEED=0.5,
    TURN_NOISE=0.15,          # radians (std dev)
    REPULSION_ACTIVE=True,
    REPULSION_RANGE=6.0,
    REPULSION_WEIGHT=1.5,
    MAX_STEPS=6000,
    # ---- ABM parameters ----
    sector_size=6,
    comm_range=10.0,
    hearing_range=15.0,
    call_chance=0.01,
    call_error=3.0,
    goal_weight=1.5,
    sector_timeout=150,
    investigate_timeout=80,
    memory_active=True,       # False = random patrol baseline
    comm_active=True,         # False = drones never share
    hotspots_active=True,     # drones share "hot" sectors near finds
    hot_bonus=15.0,
    adaptive_calls=True,      # weaker survivors call more often
    # ---- shared realism module ----
    charge_rate=5,
    return_margin=30,
    rubble_share=0.7,
    critical_share=0.4,
    critical_decay=0.08,
    stable_decay=0.02,
    found_decay_factor=0.5,
    detect_prob_near=0.95,
    detect_prob_edge=0.40,
    rescue_team_count=3,
    rescue_speed=0.35,
    rescue_time=20,
    failure_chance=0.0002,
)

# Same layout as the NetLogo model: (cx, cy, half_w, half_h, type, collapsed)
BUILDINGS = [
    (MIN + 14, MAX - 14, 5, 4, "warehouse", True),
    (MAX - 14, MAX - 14, 6, 6, "hospital", True),
    (MAX - 13, 10, 5, 5, "highrise", False),
    (9, MAX - 13, 5, 4, "residential", True),
    (MIN + 14, 10, 4, 5, "warehouse", True),
    (-9, 14, 4, 4, "warehouse", True),
    (14, -9, 5, 4, "highrise", True),
    (MIN + 15, -15, 4, 4, "residential", True),
    (8, -25, 3, 3, "warehouse", True),
    (-16, -8, 3, 2, "residential", True),
]

DRONE_COLORS = [(0, 240, 255), (255, 230, 0), (180, 100, 255), (0, 255, 180),
                (255, 122, 217), (125, 255, 90), (255, 157, 60), (90, 169, 255)]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def in_world(x, y):
    return MIN <= x <= MAX and MIN <= y <= MAX


def dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


def to_heading(vx, vy):
    """NetLogo atan: compass heading of a vector."""
    return math.degrees(math.atan2(vx, vy)) % 360


def nl_round(v):
    """NetLogo rounds .5 up (Python's round() uses banker's rounding)."""
    return math.floor(v + 0.5)


# ============================================================================ AGENTS
@dataclass
class Drone:
    id: int
    name: str
    color: tuple
    x: float
    y: float
    heading: float
    battery: float
    status: str = "search"              # search | investigate | return | charging | dead
    known: set = field(default_factory=set)   # PRIVATE MEMORY: sectors known searched
    hot: set = field(default_factory=set)     # believed survivor hotspots
    target: tuple | None = None         # sector it is flying to
    goal_x: float = 0.0
    goal_y: float = 0.0
    task_timer: int = 0
    found_count: int = 0
    found_before: int = 0
    px: float = 0.0                     # previous-tick position (for smooth drawing)
    py: float = 0.0
    pheading: float = 0.0


@dataclass
class Survivor:
    id: int
    x: int
    y: int
    priority: str                       # critical | stable
    health: float = 100.0
    state: str = "waiting"              # waiting | found | rescued | lost
    assigned: bool = False
    found_by: int = -1


@dataclass
class Rescuer:
    id: int
    name: str
    x: float
    y: float
    heading: float = 180.0
    target: Survivor | None = None
    on_scene: int = 0
    path_memory: list = field(default_factory=list)
    next: tuple | None = None
    px: float = 0.0
    py: float = 0.0


@dataclass
class Building:
    id: int
    cx: int
    cy: int
    hw: int
    hh: int
    type: str
    collapsed: bool
    rubble: tuple | None = None
    fire: bool = False


# ============================================================================ MODEL
class Simulation:
    def __init__(self, params: dict | None = None, seed: int = 42):
        self.p = dict(DEFAULTS)
        if params:
            self.p.update(params)
        self.seed = seed
        self.rng = random.Random(seed)
        self.setup()

    # ------------------------------------------------------------------ SETUP
    def setup(self):
        self.tick = 0
        self.over = False
        self.status = "Sweeping City..."
        self.events = []        # (tick, type, message, extra) - drained by the renderer
        self.links = []         # radio links made this tick (id_a, id_b)
        self.pings = []         # help calls made this tick (x, y, responder_id)
        self.history = []       # every 5 ticks, for charts
        self.m = dict(found=0, critical_found=0, rescued=0, critical_rescued=0,
                      lost=0, critical_lost=0, drone_failures=0, help_calls=0,
                      messages=0, new_scans=0, repeat_scans=0, redundancy=0.0,
                      coverage=0.0, avg_knowledge=0.0,
                      coverage50=-1, coverage90=-1, all_located=-1)
        self.setup_map()
        self.setup_sectors()
        self.setup_survivors()
        self.setup_drones()
        self.setup_rescuers()
        self.update_metrics()

    def setup_map(self):
        self.obstacle = [[False] * W for _ in range(W)]       # [x - MIN][y - MIN]
        self.owner = [[-1] * W for _ in range(W)]
        self.visited = [[False] * W for _ in range(W)]
        self.last_scan = [[-9999] * W for _ in range(W)]
        self.rubble_sites, self.fire_sites, self.buildings = [], [], []

        for bid, (cx, cy, hw, hh, btype, collapsed) in enumerate(BUILDINGS):
            for x in range(cx - hw, cx + hw + 1):
                for y in range(cy - hh, cy + hh + 1):
                    if in_world(x, y):
                        self.obstacle[x - MIN][y - MIN] = True
                        self.owner[x - MIN][y - MIN] = bid
            b = Building(bid, cx, cy, hw, hh, btype, collapsed)
            if collapsed:
                rx, ry = cx + hw, cy - hh
                b.rubble = (rx, ry)
                self.rubble_sites.append((rx, ry))
                for x in range(rx - 1, rx + 2):
                    for y in range(ry - 1, ry + 2):
                        if in_world(x, y):
                            self.obstacle[x - MIN][y - MIN] = False
                            self.owner[x - MIN][y - MIN] = -1
                if self.rng.random() < 0.6:
                    b.fire = True
                    self.fire_sites.append((cx + hw - 1, cy - hh + 1))
            self.buildings.append(b)

        self.base = (MIN + 5, MIN + 5)
        self.open_cells = [(x, y) for x in range(MIN, MAX + 1) for y in range(MIN, MAX + 1)
                           if not self.obstacle[x - MIN][y - MIN]]

    def is_obstacle(self, x, y):
        return self.obstacle[x - MIN][y - MIN]

    def cell_at(self, x, y):
        """NetLogo patch-at: the cell containing a point, or None outside the world."""
        cx, cy = nl_round(x), nl_round(y)
        return (cx, cy) if in_world(cx, cy) else None

    # ---- sectors ----
    def setup_sectors(self):
        s = self.p["sector_size"]
        n = math.ceil(W / s)
        self.all_sectors, self.sector_centre = [], {}
        for i in range(n):
            for j in range(n):
                cx = min(MAX, MIN + i * s + s / 2)
                cy = min(MAX, MIN + j * s + s / 2)
                c = self.cell_at(cx, cy)
                if c and not self.is_obstacle(*c):
                    self.all_sectors.append((i, j))
                    self.sector_centre[(i, j)] = (cx, cy)

    def sector_of(self, x, y):
        s = self.p["sector_size"]
        return (math.floor((x - MIN) / s), math.floor((y - MIN) / s))

    # ---- survivors ----
    def near_rubble(self, x, y):
        return any(abs(rx - x) <= 4 and abs(ry - y) <= 4 for rx, ry in self.rubble_sites)

    def setup_survivors(self):
        p, rng = self.p, self.rng
        open_ground = [(x, y) for x, y in self.open_cells if x > MIN + 11 or y > MIN + 11]
        rubble = [c for c in open_ground if self.near_rubble(*c)]
        total = min(p["SURVIVOR_COUNT"], len(open_ground))
        n_rubble = min(round(total * p["rubble_share"]), len(rubble))
        chosen = rng.sample(rubble, n_rubble)
        used = set(chosen)
        rest = [c for c in open_ground if c not in used]
        chosen += rng.sample(rest, min(total - n_rubble, len(rest)))
        self.survivors = [
            Survivor(i, x, y, "critical" if rng.random() < p["critical_share"] else "stable")
            for i, (x, y) in enumerate(chosen)
        ]

    # ---- drones ----
    def setup_drones(self):
        p = self.p
        self.drones = []
        for i in range(p["DRONE_COUNT"]):
            x = y = MIN + 2 + i * 1.5
            h = 45 + i * 30
            self.drones.append(Drone(i, f"Drone {i + 1}", DRONE_COLORS[i % len(DRONE_COLORS)],
                                     x, y, h, p["INITIAL_BATTERY"], px=x, py=y, pheading=h))

    # ---- rescue teams ----
    def setup_rescuers(self):
        best = min(self.open_cells, key=lambda c: dist(c[0], c[1], MAX - 14, MAX - 23))
        self.hospital = best
        self.rescuers = [Rescuer(i, f"Team {chr(65 + i)}", best[0], best[1], px=best[0], py=best[1])
                         for i in range(self.p["rescue_team_count"])]

    def log(self, etype, msg, **extra):
        self.events.append((self.tick, etype, msg, extra))

    def drain_events(self):
        e, self.events = self.events, []
        return e

    # ===================================================================== GO
    def step(self) -> bool:
        """Advance one tick. Returns False once the mission is over."""
        if self.over or self.check_over():
            return False
        self.links, self.pings = [], []
        for d in self.drones:
            d.px, d.py, d.pheading = d.x, d.y, d.heading
        for r in self.rescuers:
            r.px, r.py = r.x, r.y

        self.update_survivors()
        self.survivors_call_for_help()
        order = self.drones[:]
        self.rng.shuffle(order)            # NetLogo "ask" uses random order
        for d in order:
            self.drone_step(d)
        self.update_rescuers()
        self.update_environment()          # ABM: nothing (patches are a static map); CA: grid rules
        self.update_metrics()
        self.tick += 1
        if self.tick % 5 == 0:
            m = self.m
            self.history.append((self.tick, m["coverage"], m["found"], m["rescued"], m["lost"]))
        self.check_over()
        return True

    def run(self):
        while self.step():
            pass
        return self

    def update_environment(self):
        """Patches have NO update rules in the ABM. The CA version overrides this."""

    def check_over(self):
        if self.over:
            return True
        m = self.m
        if not any(s.state in ("waiting", "found") for s in self.survivors):
            self.status = f"Mission Complete: {m['rescued']} rescued, {m['lost']} lost"
        elif not any(d.status != "dead" for d in self.drones):
            self.status = "Mission Failed: All Drones Lost"
        elif self.tick >= self.p["MAX_STEPS"]:
            self.status = "Mission Stopped: Time Limit"
        else:
            return False
        self.over = True
        self.log("mission", self.status)
        return True

    # ======================================================= SURVIVOR AGENTS
    def update_survivors(self):
        p, m = self.p, self.m
        for s in self.survivors:
            if s.state not in ("waiting", "found"):
                continue
            loss = p["critical_decay"] if s.priority == "critical" else p["stable_decay"]
            if s.state == "found":
                loss *= p["found_decay_factor"]
            s.health -= loss
            if s.health <= 0:
                s.health = 0
                s.state = "lost"
                m["lost"] += 1
                if s.priority == "critical":
                    m["critical_lost"] += 1
                self.log("lost", f"A {s.priority} survivor was lost", survivor=s.id)

    def survivors_call_for_help(self):
        p = self.p
        for s in self.survivors:
            if s.state != "waiting":
                continue
            # adaptive behaviour: weaker survivors call more often (1x .. 3x)
            urgency = 1 + (100 - s.health) / 50 if p["adaptive_calls"] else 1
            if self.rng.random() < p["call_chance"] * urgency:
                self.call_for_help(s)

    def call_for_help(self, s):
        """A survivor shouts / phones with an approximate location. Searching
        drones that hear it AND have battery for the detour respond; the
        nearest one takes the job."""
        p = self.p
        self.m["help_calls"] += 1
        sx = clamp(s.x + self.rng.gauss(0, p["call_error"]), MIN, MAX)
        sy = clamp(s.y + self.rng.gauss(0, p["call_error"]), MIN, MAX)
        listeners = [d for d in self.drones
                     if d.status == "search"
                     and dist(d.x, d.y, s.x, s.y) <= p["hearing_range"]
                     and d.battery > dist(d.x, d.y, sx, sy) / p["SPEED"] + self.battery_needed_to_get_home(d) + 20]
        responder = None
        if listeners:
            responder = min(listeners, key=lambda d: dist(d.x, d.y, s.x, s.y))
            responder.status = "investigate"
            responder.goal_x, responder.goal_y = sx, sy
            responder.task_timer = 0
            responder.found_before = responder.found_count
            self.log("call", f"Help call heard - {responder.name} responding", drone=responder.id)
        else:
            self.log("call", "Help call - no drone in range")
        self.pings.append((sx, sy, responder.id if responder else -1))

    # ===================================================== DRONE STATE MACHINE
    def drone_step(self, d: Drone):
        p = self.p
        if d.status == "dead":
            return
        if d.status == "charging":
            self.recharge(d)
            return
        if self.rng.random() < p["failure_chance"]:
            self.m["drone_failures"] += 1
            self.crash(d, "random breakdown")
            return

        # DECISION: time to go home?
        if d.status != "return" and d.battery <= self.battery_needed_to_get_home(d):
            d.status = "return"
            d.target = None
            self.log("return", f"{d.name} low battery - returning to base", drone=d.id)

        if d.status == "search":
            self.do_search(d)
        elif d.status == "investigate":
            self.do_investigate(d)
        elif d.status == "return":
            self.do_return(d)

        if d.status != "charging":
            self.perform_scan(d)
            self.share_information(d)
        if d.battery <= 0 and d.status != "charging":
            self.crash(d, "battery depleted")

    def fly_forward(self, d):
        h = math.radians(d.heading)
        self.fly_toward(d, d.x + 5 * math.sin(h), d.y + 5 * math.cos(h))

    def do_search(self, d):
        p = self.p
        if not p["memory_active"]:
            self.fly_forward(d)
            return
        here = self.sector_of(d.x, d.y)
        if here in self.sector_centre:          # only searchable sectors go in memory
            d.known.add(here)
        if d.target is None or d.target in d.known:
            self.choose_target_sector(d)
        if d.target is None:
            self.fly_forward(d)
            return
        d.task_timer += 1
        if d.task_timer > p["sector_timeout"]:
            # can't reach it (blocked by buildings) -> give up and pick another
            d.known.add(d.target)
            self.choose_target_sector(d)
        if d.target is None:
            self.fly_forward(d)
        else:
            self.fly_toward(d, *self.sector_centre[d.target])

    def choose_target_sector(self, d):
        p = self.p
        options = [s for s in self.all_sectors if s not in d.known]
        # local coordination (radio): avoid sectors nearby searching drones already chose
        if p["comm_active"]:
            taken = {o.target for o in self.drones
                     if o is not d and o.status == "search" and o.target is not None
                     and dist(o.x, o.y, d.x, d.y) <= p["comm_range"]}
            free = [s for s in options if s not in taken]
            if free:
                options = free
        if not options:
            d.target = None
        else:
            def score(s):
                cx, cy = self.sector_centre[s]
                sc = dist(d.x, d.y, cx, cy) + self.rng.random() * p["sector_size"]
                if p["hotspots_active"] and s in d.hot:
                    sc -= p["hot_bonus"]
                return sc
            d.target = min(options, key=score)
        d.task_timer = 0

    def do_investigate(self, d):
        """Fly to the help call, then orbit the area (location is approximate)."""
        p = self.p
        d.task_timer += 1
        if dist(d.x, d.y, d.goal_x, d.goal_y) > p["call_error"]:
            self.fly_toward(d, d.goal_x, d.goal_y)
        else:
            a = math.radians(d.task_timer * 20)
            self.fly_toward(d, d.goal_x + p["call_error"] * math.sin(a),
                            d.goal_y + p["call_error"] * math.cos(a))
        if d.found_count > d.found_before or d.task_timer > p["investigate_timeout"]:
            d.status = "search"
            d.task_timer = 0

    def do_return(self, d):
        bx, by = self.base
        self.fly_toward(d, bx, by)
        if dist(d.x, d.y, bx, by) < 2:
            d.status = "charging"
            self.log("charge", f"{d.name} landed - charging", drone=d.id)

    def recharge(self, d):
        p = self.p
        d.battery = min(p["INITIAL_BATTERY"], d.battery + p["charge_rate"])
        if d.battery >= p["INITIAL_BATTERY"]:
            d.status = "search"
            d.target = None
            self.log("launch", f"{d.name} fully charged - relaunching", drone=d.id)

    def crash(self, d, why):
        d.status = "dead"
        d.target = None
        self.log("crash", f"{d.name} lost ({why})", drone=d.id)

    def battery_needed_to_get_home(self, d):
        return dist(d.x, d.y, *self.base) / self.p["SPEED"] + self.p["return_margin"]

    # ============================================================= MOVEMENT
    def fly_toward(self, d, tx, ty):
        p = self.p
        # 1. random wobble
        d.heading = (d.heading + self.rng.gauss(0, math.degrees(p["TURN_NOISE"]))) % 360
        h = math.radians(d.heading)
        vx, vy = math.sin(h), math.cos(h)
        mx, my = d.x, d.y

        # 2. attraction to goal
        gd = dist(mx, my, tx, ty)
        if gd > 0:
            vx += p["goal_weight"] * (tx - mx) / gd
            vy += p["goal_weight"] * (ty - my) / gd

        # 3. building repulsion (cells within radius 2)
        ox, oy = self.obstacle_push(mx, my)
        vx += 2 * ox
        vy += 2 * oy

        # 4. peer repulsion
        if p["REPULSION_ACTIVE"]:
            px = py = 0.0
            for o in self.drones:
                if o is d or o.status in ("dead", "charging"):
                    continue
                pd = dist(mx, my, o.x, o.y)
                if 0 < pd <= p["REPULSION_RANGE"]:
                    decay = 1 - pd / p["REPULSION_RANGE"]
                    px += ((mx - o.x) / pd) * decay
                    py += ((my - o.y) / pd) * decay
            vx += p["REPULSION_WEIGHT"] * px
            vy += p["REPULSION_WEIGHT"] * py

        if vx or vy:
            d.heading = to_heading(vx, vy)
        self.advance(d)
        d.battery -= 1

    def obstacle_push(self, mx, my):
        """Sum of pushes away from building cells within radius 2 (stronger when closer)."""
        ox = oy = 0.0
        rx, ry = nl_round(mx), nl_round(my)
        for x in range(rx - 2, rx + 3):
            for y in range(ry - 2, ry + 3):
                if not in_world(x, y) or not self.is_obstacle(x, y):
                    continue
                od = dist(mx, my, x, y)
                if 0 < od <= 2:
                    ox += ((mx - x) / od) / od
                    oy += ((my - y) / od) / od
        return ox, oy

    def advance(self, d):
        """5. Hard collision prevention, then move forward and bounce off the world edge."""
        p = self.p

        def ahead():
            hh = math.radians(d.heading)
            return self.cell_at(d.x + p["SPEED"] * math.sin(hh), d.y + p["SPEED"] * math.cos(hh))

        c = ahead()
        safe = c is not None and not self.is_obstacle(*c)
        tries = 0
        while not safe and tries < 8:
            d.heading = (d.heading + (45 if self.rng.random() < 0.5 else -45)) % 360
            c = ahead()
            safe = c is not None and not self.is_obstacle(*c)
            tries += 1
        if safe:
            hh = math.radians(d.heading)
            d.x += p["SPEED"] * math.sin(hh)
            d.y += p["SPEED"] * math.cos(hh)
        self.bounce_off_walls(d)

    def bounce_off_walls(self, d):
        h = math.radians(d.heading)
        dx, dy = math.sin(h), math.cos(h)
        if (d.x <= MIN and dx < 0) or (d.x >= MAX and dx > 0):
            d.heading = (360 - d.heading) % 360
        if (d.y <= MIN and dy < 0) or (d.y >= MAX and dy > 0):
            d.heading = (180 - d.heading) % 360
        d.x = clamp(d.x, MIN, MAX)
        d.y = clamp(d.y, MIN, MAX)

    # =========================================================== SCANNING
    def perform_scan(self, d):
        p, m = self.p, self.m
        R = p["DETECTION_RADIUS"]
        before = d.found_count
        rx, ry, r = nl_round(d.x), nl_round(d.y), math.ceil(R)
        for x in range(rx - r, rx + r + 1):
            for y in range(ry - r, ry + r + 1):
                if not in_world(x, y) or self.is_obstacle(x, y) or dist(d.x, d.y, x, y) > R:
                    continue
                i, j = x - MIN, y - MIN
                if self.visited[i][j]:
                    if self.tick - self.last_scan[i][j] > 30:
                        m["repeat_scans"] += 1
                else:
                    self.visited[i][j] = True
                    m["new_scans"] += 1
                self.last_scan[i][j] = self.tick
        self.detect_survivors(d)
        if p["hotspots_active"] and d.found_count > before:
            self.mark_hotspot(d)

    def detect_survivors(self, d):
        """Imperfect sensor: chance falls linearly from near to edge of the radar."""
        p, m = self.p, self.m
        R = p["DETECTION_RADIUS"]
        if R <= 0:
            return
        for s in self.survivors:
            if s.state != "waiting":
                continue
            sd = dist(d.x, d.y, s.x, s.y)
            if sd > R:
                continue
            prob = p["detect_prob_near"] - (p["detect_prob_near"] - p["detect_prob_edge"]) * (sd / R)
            if self.rng.random() < prob:
                s.state = "found"
                s.found_by = d.id
                m["found"] += 1
                if s.priority == "critical":
                    m["critical_found"] += 1
                d.found_count += 1
                self.log("found", f"{d.name} geotagged a {s.priority.upper()} survivor",
                         drone=d.id, survivor=s.id)

    def mark_hotspot(self, d):
        """Survivors cluster around rubble: mark this sector and its neighbours hot."""
        i, j = self.sector_of(d.x, d.y)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                k = (i + a, j + b)
                if k in self.sector_centre:
                    d.hot.add(k)

    # ====================================================== COMMUNICATION
    def share_information(self, d):
        """Drones within radio range pool their memories."""
        p = self.p
        if not p["comm_active"]:
            return
        partners = [o for o in self.drones
                    if o is not d and o.status not in ("dead", "charging")
                    and dist(o.x, o.y, d.x, d.y) <= p["comm_range"]]
        if not partners:
            return
        pooled, pooled_hot = set(d.known), set(d.hot)
        for o in partners:
            pooled |= o.known
            pooled_hot |= o.hot
        d.known, d.hot = set(pooled), set(pooled_hot)
        for o in partners:
            o.known, o.hot = set(pooled), set(pooled_hot)
            link = (min(d.id, o.id), max(d.id, o.id))
            if link not in self.links:
                self.links.append(link)
        self.m["messages"] += len(partners)

    # ===================================================== RESCUE TEAMS
    def update_rescuers(self):
        p = self.p
        for r in self.rescuers:
            if r.target is not None and r.target.state != "found":
                r.target, r.on_scene = None, 0
            if r.target is None:
                self.choose_rescue_target(r)
            if r.target is None:
                if dist(r.x, r.y, *self.hospital) > 0.5:
                    self.drive_toward(r, *self.hospital)
            elif dist(r.x, r.y, r.target.x, r.target.y) < 1.2:
                r.on_scene += 1
                if r.on_scene >= p["rescue_time"]:
                    self.complete_rescue(r)
            else:
                self.drive_toward(r, r.target.x, r.target.y)

    def choose_rescue_target(self, r):
        options = [s for s in self.survivors if s.state == "found" and not s.assigned]
        if not options:
            return
        urgent = [s for s in options if s.priority == "critical"]
        if urgent:
            options = urgent
        lowest = min(s.health for s in options)
        options = [s for s in options if s.health <= lowest + 10]
        r.target = min(options, key=lambda s: dist(r.x, r.y, s.x, s.y))
        r.target.assigned = True
        r.on_scene, r.path_memory, r.next = 0, [], None
        self.log("dispatch", f"{r.name} dispatched to a {r.target.priority} survivor", survivor=r.target.id)

    def complete_rescue(self, r):
        s = r.target
        s.state = "rescued"
        self.m["rescued"] += 1
        if s.priority == "critical":
            self.m["critical_rescued"] += 1
        self.log("rescued", f"{r.name} rescued a {s.priority} survivor", survivor=s.id)
        r.target, r.on_scene = None, 0

    def drive_toward(self, r, gx, gy):
        """Step to the open neighbour closest to the goal, never revisiting the last 40 cells."""
        p = self.p
        if r.next is None or dist(r.x, r.y, *r.next) < 0.2:
            if r.next is not None:
                r.x, r.y = r.next
            hx, hy = nl_round(r.x), nl_round(r.y)
            r.path_memory.append((hx, hy))
            if len(r.path_memory) > 40:
                r.path_memory.pop(0)
            nbrs = [(hx + a, hy + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
                    if (a or b) and in_world(hx + a, hy + b) and not self.is_obstacle(hx + a, hy + b)]
            options = [c for c in nbrs if c not in r.path_memory]
            if not options:
                r.path_memory = []
                options = nbrs
            r.next = min(options, key=lambda c: dist(c[0], c[1], gx, gy)) if options else None
        if r.next is not None:
            dd = dist(r.x, r.y, *r.next)
            if dd > 0:
                r.heading = to_heading(r.next[0] - r.x, r.next[1] - r.y)
                step = min(p["rescue_speed"], dd)
                r.x += step * (r.next[0] - r.x) / dd
                r.y += step * (r.next[1] - r.y) / dd

    # ============================================================ METRICS
    def coverage_now(self):
        open_n = vis = 0
        for i in range(W):
            for j in range(W):
                if not self.obstacle[i][j]:
                    open_n += 1
                    if self.visited[i][j]:
                        vis += 1
        return vis / open_n * 100 if open_n else 0

    def update_metrics(self):
        m = self.m
        m["coverage"] = self.coverage_now()
        if m["coverage50"] == -1 and m["coverage"] >= 50:
            m["coverage50"] = self.tick
            self.log("milestone", "50% of the city swept")
        if m["coverage90"] == -1 and m["coverage"] >= 90:
            m["coverage90"] = self.tick
            self.log("milestone", "90% of the city swept")
        if m["all_located"] == -1 and self.tick > 0 and not any(s.state == "waiting" for s in self.survivors):
            m["all_located"] = self.tick
            self.log("milestone", "No survivor left undetected")
        total = m["new_scans"] + m["repeat_scans"]
        m["redundancy"] = 100 * m["repeat_scans"] / total if total else 0
        alive = [d for d in self.drones if d.status != "dead"]
        m["avg_knowledge"] = (sum(len(d.known) for d in alive) / len(alive) / len(self.all_sectors) * 100
                              if alive and self.all_sectors else 0)


if __name__ == "__main__":
    sim = Simulation(seed=1).run()
    print(sim.status, "at tick", sim.tick)
    print({k: round(v, 1) if isinstance(v, float) else v for k, v in sim.m.items()})
