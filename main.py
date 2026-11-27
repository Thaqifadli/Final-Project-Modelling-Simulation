"""
main.py - runs the drone swarm models with a Pygame view.

Two models share the same city, survivors, sensors and rescue teams:
  ABM (sim.py)    - intelligence inside the drones: private memory, radio sharing
  CA  (sim_ca.py) - intelligence in the environment: scent / frontier / signal
                    cellular automata that drones read (stigmergy)

Each frame: advance the model N ticks, then draw its current state.
This file only draws; all decisions happen in sim.py / sim_ca.py.

Run:  python main.py            (or  python main.py --ca  to start with the CA model)
Keys: Space play/pause · S step · R reset · +/- speed · M switch ABM/CA
      L cycle CA layer · 1-8 select a drone · Esc clear · P screenshot
"""
import math
import os
import random
import sys
import time
from collections import deque

import numpy as np
import pygame

import sprites
from city import CityLayers
from sim import MIN, MAX, W, Simulation
from sim_ca import CASimulation
from ui import Panel

CA_LAYERS = ["All layers", "Scent", "Frontier", "Signal", "Off"]
BREAKDOWN_LEVELS = [0.0, 0.0002, 0.0005, 0.001, 0.002]      # chance per flying drone per tick

CELL = 13                                   # pixels per map cell (logical)
PAD = 16
MAP_PX = W * CELL                           # 845
MAP_X, MAP_Y = PAD, (880 - MAP_PX) // 2
PANEL_X = MAP_X + MAP_PX + PAD
LOGICAL = (1440, 880)
SPEEDS = [1, 2, 5, 10, 20, 30, 60, 120, 240, 480, 960]
STATUS_FX = {"investigate": (255, 77, 77), "return": (255, 210, 63), "charging": (63, 169, 255)}


def sx(x):                                  # world -> screen
    return MAP_X + (x - MIN + 0.5) * CELL


def sy(y):
    return MAP_Y + (MAX - y + 0.5) * CELL


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_angle(a, b, t):
    d = (b - a + 540) % 360 - 180
    return a + d * t


def make_fonts():
    sans = "segoeui,helveticaneue,arial,dejavusans"
    mono = "consolas,menlo,dejavusansmono,couriernew"
    F = pygame.font.SysFont
    return {
        "tiny": F(sans, 11), "small": F(sans, 12), "body": F(sans, 13), "bold": F(sans, 13, bold=True),
        "title": F(sans, 17, bold=True), "big": F(mono, 22, bold=True), "mono": F(mono, 13),
        "monosmall": F(mono, 11), "huge": F(sans, 52, bold=True), "banner": F(sans, 22, bold=True),
    }


class App:
    def __init__(self, model=None, locked=False):
        """model: "ABM" or "CA".  locked=True hides the model switch (used by run_abm.py / run_ca.py)."""
        pygame.init()
        pygame.display.set_caption("Drone Swarm SAR · Agent-Based Model")
        info = pygame.display.Info()
        scale = min(1.0, (info.current_w - 40) / LOGICAL[0], (info.current_h - 90) / LOGICAL[1])
        self.window = pygame.display.set_mode((int(LOGICAL[0] * scale), int(LOGICAL[1] * scale)), pygame.RESIZABLE)
        self.screen = pygame.Surface(LOGICAL)
        self.clock = pygame.time.Clock()
        self.fonts = make_fonts()
        self.panel = Panel(self.fonts, (PANEL_X, MAP_Y, LOGICAL[0] - PANEL_X - PAD, MAP_PX))

        # settings kept across resets
        self.rules = dict(memory_active=True, comm_active=True, hotspots_active=True,
                          adaptive_calls=True, REPULSION_ACTIVE=True, ca_active=True)
        self.view = dict(beams=True, trails=True, links=True, coverage=True, pins=True, hidden=True)
        self.scenario = dict(DRONE_COUNT=4, SURVIVOR_COUNT=20, DETECTION_RADIUS=4.0, seed=42,
                             failure_chance=0.0002)
        self.model = model or ("CA" if "--ca" in sys.argv else "ABM")
        self.locked = locked
        self.ca_layer = 0
        self.speed_i = 4
        self.playing = True
        self.selected = None
        self.time = 0.0

        # shared sprites
        self.pins = {k: sprites.pin(k, self.fonts["title"], 20) for k in sprites.PIN_COLORS}
        self.pins_small = {k: sprites.pin(k, self.fonts["title"], 13) for k in sprites.PIN_COLORS}
        self.amb = [sprites.ambulance(CELL, p) for p in (0, 1, 2)]
        self.amb_shadow = sprites.shadow(self.amb[0], 90)
        self.glow_fire = sprites.glow(int(CELL * 2.2), (255, 120, 40), 0.9)
        self.glow_core = sprites.glow(int(CELL * 0.9), (255, 210, 120), 1.0)
        self.glow_red = sprites.glow(int(CELL * 1.6), (255, 40, 40), 0.8)
        self.glow_blue = sprites.glow(int(CELL * 1.6), (50, 90, 255), 0.8)
        self.puff_base = sprites.puff(32)
        self.puff_cache = {}
        self.reset()

    # ================================================================ model control
    @property
    def speed(self):
        return SPEEDS[self.speed_i]

    def reset(self):
        params = dict(self.rules)
        params.update({k: v for k, v in self.scenario.items() if k != "seed"})
        if self.model == "CA":
            params = {k: v for k, v in params.items()
                      if k not in ("memory_active", "comm_active", "hotspots_active", "adaptive_calls")}
            self.sim = CASimulation(params, seed=int(self.scenario["seed"]))
        else:
            self.sim = Simulation(params, seed=int(self.scenario["seed"]))
        pygame.display.set_caption("Drone Swarm SAR · " + ("Hybrid ABM + Cellular Automata" if self.model == "CA"
                                                            else "Agent-Based Model"))
        self.ca_big = None
        self.ca_timer = 1.0
        self.layers = CityLayers(self.sim, CELL, self.fonts)
        self.acc = 0.0
        self.selected = None
        self.log_lines = deque(maxlen=40)
        self.ripples = []
        self.smoke = []
        self.cov_timer = 0
        self.cov_small = pygame.Surface((W, W), pygame.SRCALPHA)
        self.cov_big = None
        # per-drone visual state
        size = int(CELL * 2.6)
        self.dv = []
        for d in self.sim.drones:
            frames = [sprites.drone(d.color, size, a) for a in (0, 30, 60)]
            self.dv.append(dict(alt=0.0, frames=frames, dead=sprites.drone(d.color, size, dead=True),
                                shadow=sprites.shadow(frames[0]), trail=deque(maxlen=70), crashed=False,
                                badge=sprites.badge(str(d.id + 1), d.color, self.fonts["tiny"])))
        self.rv = [dict(heading=180.0) for _ in self.sim.rescuers]
        self.sv = [dict(ox=random.uniform(-0.3, 0.3), oy=random.uniform(-0.3, 0.3), seed=random.uniform(0, 10),
                        clothes=random.choice([(47, 93, 158), (138, 47, 47), (63, 107, 58), (107, 76, 138), (161, 121, 47)]))
                   for _ in self.sim.survivors]
        for fx, fy in self.sim.fire_sites:
            self.add_smoke(fx, fy, lift=self.layers.lift(fx, fy), count=26)
        self.handle_events_from_sim()
        self.update_coverage()

    def toggle_play(self):
        self.playing = not self.playing

    def step_once_paused(self):
        self.playing = False
        self.step_once()

    def change_speed(self, k):
        self.speed_i = max(0, min(len(SPEEDS) - 1, self.speed_i + k))

    def flip_rule(self, key):
        self.rules[key] = not self.rules[key]
        self.sim.p[key] = self.rules[key]           # agents use the new rule from the next tick

    def flip_view(self, key):
        self.view[key] = not self.view[key]

    def switch_model(self):
        if self.locked:
            return
        self.model = "CA" if self.model == "ABM" else "ABM"
        self.reset()

    @property
    def ca_layer_name(self):
        return CA_LAYERS[self.ca_layer]

    def cycle_ca_layer(self):
        self.ca_layer = (self.ca_layer + 1) % len(CA_LAYERS)
        self.ca_timer = 1.0

    def set_scenario(self, key, value):
        self.scenario[key] = value

    def change_breakdown(self, k):
        """Step through the breakdown levels. Applies LIVE: drones use it from the next tick."""
        i = BREAKDOWN_LEVELS.index(self.scenario["failure_chance"]) if self.scenario["failure_chance"] in BREAKDOWN_LEVELS else 1
        i = max(0, min(len(BREAKDOWN_LEVELS) - 1, i + k))
        self.scenario["failure_chance"] = BREAKDOWN_LEVELS[i]
        self.sim.p["failure_chance"] = BREAKDOWN_LEVELS[i]
        self.log_lines.appendleft((self.sim.tick, "milestone",
                                   f"Breakdown chance set to {BREAKDOWN_LEVELS[i] * 100:g}% per tick"))

    def select(self, i):
        self.selected = None if self.selected == i else i

    def screenshot(self):
        os.makedirs("screenshots", exist_ok=True)
        path = os.path.join("screenshots", time.strftime("sar_%Y%m%d_%H%M%S.png"))
        pygame.image.save(self.screen, path)
        self.log_lines.appendleft((self.sim.tick, "milestone", f"Screenshot saved: {path}"))

    def step_once(self):
        if self.sim.over:
            return
        self.sim.step()
        self.handle_events_from_sim()

    def handle_events_from_sim(self):
        sim = self.sim
        busy = len(self.ripples) > 30
        for x, y, _ in sim.pings:
            if not busy:
                self.ripples.append([x, y, sim.p["hearing_range"], (255, 77, 77), 2.0, 0.0])
        for t, etype, msg, extra in sim.drain_events():
            if etype in ("call",) and "responding" not in msg:
                continue
            if etype not in ("charge", "launch"):
                self.log_lines.appendleft((t, etype, msg))
            s = sim.survivors[extra["survivor"]] if "survivor" in extra else None
            if s and not busy:
                if etype == "found":
                    self.ripples.append([s.x, s.y, 3, (16, 185, 129), 1.3, 0.0])
                elif etype == "rescued":
                    self.ripples.append([s.x, s.y, 2.5, (34, 195, 230), 1.3, 0.0])

    # ================================================================ effects
    def add_smoke(self, x, y, lift=0.0, count=24, strength=1.0, color=None):
        parts = [[random.uniform(0, 7), random.uniform(5, 8), random.random()] for _ in range(count)]
        self.smoke.append(dict(x=x, y=y, lift=lift, parts=parts, strength=strength))

    def puff(self, radius, alpha):
        key = (max(4, int(radius) // 3 * 3), max(0, min(255, int(alpha) // 12 * 12)))
        img = self.puff_cache.get(key)
        if img is None:
            img = pygame.transform.smoothscale(self.puff_base, (key[0] * 2, key[0] * 2))
            img.set_alpha(key[1])
            self.puff_cache[key] = img
        return img

    def update_coverage(self):
        sim, t = self.sim, self.sim.tick
        surf = self.cov_small
        for i in range(W):
            for j in range(W):
                if not sim.visited[i][j]:
                    surf.set_at((i, W - 1 - j), (0, 0, 0, 0))
                else:
                    fresh = max(0.0, 1 - (t - sim.last_scan[i][j]) / 25)
                    surf.set_at((i, W - 1 - j), (int(40 + 60 * fresh), int(190 + 50 * fresh), 255, int(46 + 90 * fresh)))
        self.cov_big = pygame.transform.smoothscale(surf, (MAP_PX, MAP_PX))

    def update_ca_overlay(self):
        """Paint the three CA layers into one RGBA image (numpy), then scale it to the map."""
        sim, layer = self.sim, CA_LAYERS[self.ca_layer]
        if self.model != "CA" or layer == "Off":
            self.ca_big = None
            return
        p = sim.p
        rgb = np.zeros((W, W, 3))
        a = np.zeros((W, W))

        def over(color, alpha):                      # "A over B" compositing per cell
            nonlocal rgb, a
            alpha = np.clip(alpha, 0, 1)
            out_a = alpha + a * (1 - alpha)
            safe = np.where(out_a > 0, out_a, 1)
            rgb = (np.array(color)[None, None, :] * alpha[..., None] +
                   rgb * (a * (1 - alpha))[..., None]) / safe[..., None]
            a = out_a

        if layer in ("All layers", "Signal"):
            sig = sim.signal / p["signal_strength"]
            vis = np.where(sim.signal > p["signal_threshold"], np.sqrt(sig), 0)
            over((255, 60, 140), vis * 0.85)
        if layer in ("All layers", "Scent"):
            over((255, 160, 40), sim.scent / p["scent_deposit"] * 0.6)
        if layer in ("All layers", "Frontier"):
            over((90, 255, 170), sim.frontier * 0.85)

        img = np.dstack([rgb, a * 255]).astype(np.uint8)       # [x, y_world, rgba]
        img = np.ascontiguousarray(img.transpose(1, 0, 2)[::-1])  # rows = screen rows (north on top)
        frombytes = getattr(pygame.image, "frombytes", None) or pygame.image.fromstring
        small = frombytes(img.tobytes(), (W, W), "RGBA")
        self.ca_big = pygame.transform.smoothscale(small, (MAP_PX, MAP_PX))

    def draw_ca_legend(self):
        f = self.fonts["tiny"]
        items = [("Scent (swept recently)", (255, 160, 40)), ("Frontier (edge of unknown)", (90, 255, 170)),
                 ("Victim signal", (255, 60, 140))]
        layer = CA_LAYERS[self.ca_layer]
        x, y = MAP_X + 10, MAP_Y + MAP_PX - 30
        w = 22 + sum(f.size(t)[0] + 26 for t, _ in items) + f.size(f"CA: {layer}  (L)")[0]
        box = pygame.Surface((w, 22), pygame.SRCALPHA)
        pygame.draw.rect(box, (10, 14, 20, 210), box.get_rect(), border_radius=8)
        self.screen.blit(box, (x, y))
        img = f.render(f"CA: {layer}  (L)", True, (240, 244, 248))
        self.screen.blit(img, (x + 10, y + 4))
        lx = x + 18 + img.get_width()
        for text, col in items:
            pygame.draw.rect(self.screen, col, (lx, y + 7, 10, 9), border_radius=2)
            t = f.render(text, True, (200, 208, 216))
            self.screen.blit(t, (lx + 14, y + 4))
            lx += t.get_width() + 26

    # ================================================================ drawing
    def draw_map(self, dt, alpha):
        scr, sim, C, t = self.screen, self.sim, CELL, self.time
        scr.blit(self.layers.ground, (MAP_X, MAP_Y))
        if self.view["coverage"] and self.cov_big:
            scr.blit(self.cov_big, (MAP_X, MAP_Y))
        if self.ca_big is not None:
            scr.blit(self.ca_big, (MAP_X, MAP_Y))
        if self.selected is not None and self.model == "ABM":
            self.draw_memory(self.sim.drones[self.selected])
        scr.blit(self.layers.city, (MAP_X, MAP_Y))

        fx = pygame.Surface((MAP_PX, MAP_PX), pygame.SRCALPHA)   # translucent effects
        ox, oy = -MAP_X, -MAP_Y

        # ---- ripples (help calls, finds, rescues)
        for rp in self.ripples:
            rp[5] += dt
            k = rp[5] / rp[4]
            r = (0.3 + rp[2] * (1 - (1 - min(1, k)) ** 2.2)) * C
            pygame.draw.circle(fx, (*rp[3], int(230 * max(0, 1 - k))), (sx(rp[0]) + ox, sy(rp[1]) + oy), r, 2)
        self.ripples = [r for r in self.ripples if r[5] < r[4]]

        # ---- drone positions this frame
        pos = []
        for d, v in zip(sim.drones, self.dv):
            x, y = lerp(d.px, d.x, alpha), lerp(d.py, d.y, alpha)
            pos.append((sx(x), sy(y), lerp_angle(d.pheading, d.heading, alpha)))

        # ---- sensor footprints, goal rings, trails, radio links
        R = sim.p["DETECTION_RADIUS"] * C
        for d, v, (px, py, h) in zip(sim.drones, self.dv, pos):
            flying = d.status not in ("charging", "dead")
            col = STATUS_FX.get(d.status, d.color)
            if flying and self.view["beams"]:
                pygame.draw.circle(fx, (*col, 34), (px + ox, py + oy), R)
                pygame.draw.circle(fx, (*col, int(150 + 60 * math.sin(t * 4 + d.id))), (px + ox, py + oy), R, 2)
            if d.status == "investigate":
                gr = sim.p["call_error"] * C
                gx, gy = sx(d.goal_x) + ox, sy(d.goal_y) + oy
                for k in range(16):                                 # dashed ring
                    a0 = k / 16 * 2 * math.pi + t
                    pygame.draw.arc(fx, (255, 77, 77, 200), (gx - gr, gy - gr, 2 * gr, 2 * gr), a0, a0 + 0.22, 2)
            if flying:
                if not v["trail"] or math.dist(v["trail"][-1], (px, py)) > 3:
                    v["trail"].append((px, py))
            if self.view["trails"] and len(v["trail"]) > 1:
                pts = list(v["trail"])
                n = len(pts)
                for k in range(1, n):
                    a = int(170 * k / n)
                    pygame.draw.line(fx, (*d.color, a), (pts[k - 1][0] + ox, pts[k - 1][1] + oy), (pts[k][0] + ox, pts[k][1] + oy), 2)
        if self.view["links"]:
            for a, b in sim.links:
                pa, pb = pos[a], pos[b]
                pygame.draw.line(fx, (216, 246, 255, 170), (pa[0] + ox, pa[1] + oy), (pb[0] + ox, pb[1] + oy), 1)

        # ---- ambulance dispatch lines + critical pulse rings
        for r in sim.rescuers:
            if r.target is not None and r.on_scene == 0:
                ax, ay = sx(lerp(r.px, r.x, alpha)) + ox, sy(lerp(r.py, r.y, alpha)) + oy
                tx, ty = sx(r.target.x) + ox, sy(r.target.y) + oy
                dist = math.hypot(tx - ax, ty - ay)
                n = int(dist // 8)
                for k in range(0, n, 2):
                    p0, p1 = k / max(1, n), min(1, (k + 1) / max(1, n))
                    pygame.draw.line(fx, (255, 90, 90, 150), (ax + (tx - ax) * p0, ay + (ty - ay) * p0),
                                     (ax + (tx - ax) * p1, ay + (ty - ay) * p1), 2)
        for s, v in zip(sim.survivors, self.sv):
            if s.state == "waiting" and s.priority == "critical" and self.view["hidden"]:
                rr = C * (0.9 + 0.35 * ((t * 1.5 + v["seed"]) % 1))
                pygame.draw.circle(fx, (229, 38, 63, int(200 * (1 - (t * 1.5 + v["seed"]) % 1))),
                                   (sx(s.x + v["ox"]) + ox, sy(s.y + v["oy"]) + oy), rr, 2)
        scr.blit(fx, (MAP_X, MAP_Y))

        self.draw_fire_and_smoke(dt)
        self.draw_survivors()
        self.draw_ambulances(alpha, dt)
        self.draw_drones(pos, dt)
        if self.model == "CA":
            self.draw_ca_legend()
            if self.selected is not None:
                self.draw_info(f"{sim.drones[self.selected].name} has no private memory and no radio: it steers only by "
                               f"reading the shared CA layers (stigmergy)", sim.drones[self.selected].color)
        if sim.over:
            self.draw_banner()

    def draw_info(self, text, color):
        img = self.fonts["small"].render(text, True, (240, 244, 248))
        box = img.get_rect(midtop=(MAP_X + MAP_PX // 2, MAP_Y + 10)).inflate(16, 8)
        pygame.draw.rect(self.screen, (12, 16, 22), box, border_radius=8)
        pygame.draw.rect(self.screen, color, box, 1, border_radius=8)
        self.screen.blit(img, img.get_rect(center=box.center))

    def draw_memory(self, d):
        """What the selected drone privately believes: searched sectors, hotspots, target."""
        sim, C = self.sim, CELL
        s = sim.p["sector_size"]
        layer = pygame.Surface((MAP_PX, MAP_PX), pygame.SRCALPHA)

        def srect(sec):
            i, j = sec
            top = MAP_PX - (j + 1) * s * C
            return pygame.Rect(i * s * C, top, s * C, s * C).clip(layer.get_rect())

        for sec in d.known:
            r = srect(sec)
            pygame.draw.rect(layer, (*d.color, 40), r)
            for k in range(-r.h, r.w, 8):                           # hatching
                pygame.draw.line(layer, (*d.color, 70), (r.x + k, r.bottom), (r.x + k + r.h, r.y), 1)
        for sec in d.hot - d.known:                                 # hotspots still worth visiting
            pygame.draw.rect(layer, (255, 150, 40, 220), srect(sec).inflate(-4, -4), 2, border_radius=4)
        if d.target is not None:
            r = srect(d.target)
            pygame.draw.rect(layer, (255, 255, 255, 240), r.inflate(-2, -2), 2, border_radius=4)
            cxp, cyp = sim.sector_centre[d.target]
            pygame.draw.line(layer, (255, 255, 255, 160), (sx(d.x) - MAP_X, sy(d.y) - MAP_Y),
                             (sx(cxp) - MAP_X, sy(cyp) - MAP_Y), 1)
        self.screen.blit(layer, (MAP_X, MAP_Y))
        f = self.fonts["small"]
        info = f"{d.name}'s private memory: {len(d.known)}/{len(sim.all_sectors)} sectors searched · " \
               f"{len(d.hot - d.known)} unsearched hotspots · target {d.target if d.target else 'none'}"
        img = f.render(info, True, (240, 244, 248))
        box = img.get_rect(midtop=(MAP_X + MAP_PX // 2, MAP_Y + 10)).inflate(16, 8)
        pygame.draw.rect(self.screen, (12, 16, 22), box, border_radius=8)
        pygame.draw.rect(self.screen, d.color, box, 1, border_radius=8)
        self.screen.blit(img, img.get_rect(center=box.center))

    def draw_fire_and_smoke(self, dt):
        scr, C, t = self.screen, CELL, self.time
        for fx, fy in self.sim.fire_sites:
            px, py = sx(fx), sy(fy) - self.layers.lift(fx, fy)
            g = self.glow_fire
            flick = 0.85 + 0.25 * math.sin(t * 13 + fx) + 0.1 * random.random()
            gi = pygame.transform.smoothscale(g, (int(g.get_width() * flick), int(g.get_height() * flick)))
            scr.blit(gi, gi.get_rect(center=(px, py)), special_flags=pygame.BLEND_ADD)
            for k in range(6):
                ang = k * 1.1 + fx
                fxp = px + math.cos(ang) * C * 0.9 + random.uniform(-2, 2)
                fyp = py + math.sin(ang) * C * 0.7 - random.uniform(0, C * 0.6)
                core = self.glow_core
                sc = random.uniform(0.6, 1.2)
                ci = pygame.transform.smoothscale(core, (int(core.get_width() * sc), int(core.get_height() * sc)))
                scr.blit(ci, ci.get_rect(center=(fxp, fyp)), special_flags=pygame.BLEND_ADD)
        # smoke drifts north-east with the wind
        for src in self.smoke:
            bx, by = sx(src["x"]), sy(src["y"]) - src["lift"]
            for p in src["parts"]:
                p[0] += dt
                if p[0] > p[1]:
                    p[0], p[2] = 0.0, random.random()
                k = p[0] / p[1]
                px = bx + p[0] * C * 0.9 + math.sin(p[2] * 20 + t) * 3
                py = by - p[0] * C * (1.2 + p[2] * 0.6)
                radius = C * (0.6 + k * 2.8) * src["strength"]
                a = 255 * min(1, k * 6) * (1 - k) * 0.75 * src["strength"]
                img = self.puff(radius, a)
                scr.blit(img, img.get_rect(center=(px, py)))

    def draw_survivors(self):
        scr, C, t = self.screen, CELL, self.time
        for s, v in zip(self.sim.survivors, self.sv):
            if s.state == "waiting" and not self.view["hidden"]:
                continue
            px, py = sx(s.x + v["ox"]), sy(s.y + v["oy"])
            if s.state == "rescued":
                pygame.draw.circle(scr, (34, 195, 230), (px, py), C * 0.45, 2)
            elif s.state == "lost":
                pygame.draw.ellipse(scr, (40, 40, 42), (px - C * 0.55 + 2, py - C * 0.2 + 2, C * 1.1, C * 0.4))
                pygame.draw.ellipse(scr, (95, 100, 106), (px - C * 0.55, py - C * 0.2, C * 1.1, C * 0.4))
                pygame.draw.circle(scr, (150, 130, 115), (px + C * 0.55, py), C * 0.18)
            else:
                shadow = pygame.Surface((C * 2, C * 2), pygame.SRCALPHA)
                pygame.draw.ellipse(shadow, (0, 0, 0, 90), (C * 0.5, C * 0.7, C * 1.0, C * 0.6))
                scr.blit(shadow, (px - C * 0.8, py - C * 0.8))
                # waving arm
                wave = math.sin(t * (9 if s.priority == "critical" else 5) + v["seed"]) if s.state == "waiting" else 1.0
                ang = -math.pi / 2 + 0.6 + wave * 0.5
                pygame.draw.line(scr, v["clothes"], (px + C * 0.2, py - C * 0.05),
                                 (px + C * 0.2 + math.cos(ang) * C * 0.55, py + math.sin(ang) * C * 0.55), 3)
                pygame.draw.ellipse(scr, v["clothes"], (px - C * 0.32, py - C * 0.22, C * 0.64, C * 0.44))
                pygame.draw.circle(scr, (198, 146, 118), (px, py - C * 0.02), C * 0.2)
                pygame.draw.circle(scr, (60, 44, 34), (px, py - C * 0.08), C * 0.14)   # hair
            if self.view["pins"]:
                kind = s.priority if s.state == "waiting" else s.state
                img = self.pins_small[kind] if s.state in ("rescued", "lost") else self.pins[kind]
                if s.state == "waiting" and s.priority == "critical":
                    k = 1 + 0.15 * math.sin(t * 6 + v["seed"])
                    img = pygame.transform.smoothscale(img, (int(img.get_width() * k), int(img.get_height() * k)))
                bob = math.sin(t * 2 + v["seed"]) * 2
                scr.blit(img, img.get_rect(midbottom=(px, py - C * 0.35 + bob)))
                if s.state in ("waiting", "found"):                       # health bar
                    hb = pygame.Rect(px - 10, py + C * 0.45, 20, 3)
                    pygame.draw.rect(scr, (30, 30, 30), hb)
                    hc = (16, 185, 129) if s.health > 60 else (242, 165, 22) if s.health > 30 else (239, 68, 68)
                    pygame.draw.rect(scr, hc, (hb.x, hb.y, int(20 * s.health / 100), 3))

    def draw_ambulances(self, alpha, dt):
        scr, C, t = self.screen, CELL, self.time
        for r, v in zip(self.sim.rescuers, self.rv):
            x, y = lerp(r.px, r.x, alpha), lerp(r.py, r.y, alpha)
            px, py = sx(x), sy(y)
            v["heading"] = lerp_angle(v["heading"], r.heading, min(1, dt * 8))
            on_job = r.target is not None
            phase = 0 if not on_job else (1 if (t * 5) % 1 < 0.5 else 2)
            img = pygame.transform.rotozoom(self.amb[phase], -v["heading"], 1)
            sh = pygame.transform.rotozoom(self.amb_shadow, -v["heading"], 1)
            scr.blit(sh, sh.get_rect(center=(px + 3, py + 3)))
            scr.blit(img, img.get_rect(center=(px, py)))
            if on_job:
                g = self.glow_red if phase == 1 else self.glow_blue
                scr.blit(g, g.get_rect(center=(px, py)), special_flags=pygame.BLEND_ADD)
            if on_job and r.on_scene > 0:                                 # treatment progress ring
                frac = r.on_scene / self.sim.p["rescue_time"]
                tx, ty = sx(r.target.x), sy(r.target.y)
                rect = pygame.Rect(tx - C, ty - C, 2 * C, 2 * C)
                pygame.draw.circle(scr, (20, 60, 40), rect.center, C, 3)
                pygame.draw.arc(scr, (16, 185, 129), rect, math.pi / 2 - frac * 2 * math.pi, math.pi / 2, 3)

    def draw_drones(self, pos, dt):
        scr, sim, C, t = self.screen, self.sim, CELL, self.time
        bx, by = sim.base
        for d, v, (px, py, h) in zip(sim.drones, self.dv, pos):
            # altitude (visual): cruise, descend near base, land to charge, fall when dead
            target = 1.0
            if d.status == "charging" or d.status == "dead":
                target = 0.0
            elif d.status == "return":
                db = math.hypot(d.x - bx, d.y - by)
                if db < 6:
                    target = lerp(0.15, 1.0, db / 6)
            v["alt"] += (target - v["alt"]) * min(1, dt * (3.5 if d.status == "dead" else 1.8))
            alt = v["alt"]
            if d.status == "dead" and not v["crashed"]:
                v["crashed"] = True
                self.add_smoke(d.x, d.y, count=12, strength=0.5)

            flying = d.status not in ("charging", "dead")
            frame = v["dead"] if d.status == "dead" else v["frames"][int(t * 30) % 3 if (flying or alt > 0.1) else 0]
            angle = -h + (35 if d.status == "dead" else 0)
            zoom = 1 + 0.14 * alt
            sh = pygame.transform.rotozoom(v["shadow"], angle, 1)
            scr.blit(sh, sh.get_rect(center=(px + alt * C * 0.9, py + alt * C * 1.2)))
            img = pygame.transform.rotozoom(frame, angle, zoom)
            scr.blit(img, img.get_rect(center=(px, py)))
            # status beacon
            col = STATUS_FX.get(d.status, d.color)
            if d.status == "dead":
                col = (40, 40, 40)
            blink = d.status != "investigate" or (t * 4) % 1 < 0.5
            if blink:
                pygame.draw.circle(scr, col, (px, py), 3)
            if self.selected == d.id:
                for k in range(12):
                    a0 = k / 12 * 2 * math.pi - t * 2
                    pygame.draw.arc(scr, (255, 255, 255), (px - C * 1.8, py - C * 1.8, C * 3.6, C * 3.6), a0, a0 + 0.3, 2)
            b = v["badge"]
            scr.blit(b, (px + C * 0.9, py - C * 1.6))

    def draw_banner(self):
        sim, scr = self.sim, self.screen
        m = sim.m
        f, fs = self.fonts["banner"], self.fonts["body"]
        title = f.render(sim.status, True, (255, 255, 255))
        sub = fs.render(f"{m['found']} located · {m['rescued']} rescued · {m['lost']} lost · "
                        f"{m['coverage']:.0f}% swept · {sim.tick} ticks   (R to run again)", True, (200, 210, 220))
        box = pygame.Rect(0, 0, max(title.get_width(), sub.get_width()) + 48, 84)
        box.center = (MAP_X + MAP_PX // 2, MAP_Y + MAP_PX // 2)
        bg = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(bg, (10, 14, 20, 215), bg.get_rect(), border_radius=14)
        scr.blit(bg, box)
        pygame.draw.rect(scr, (63, 208, 255), box, 1, border_radius=14)
        scr.blit(title, title.get_rect(midtop=(box.centerx, box.y + 14)))
        scr.blit(sub, sub.get_rect(midtop=(box.centerx, box.y + 50)))

    # ================================================================ main loop
    def to_logical(self, pos):
        ww, wh = self.window.get_size()
        return int(pos[0] * LOGICAL[0] / ww), int(pos[1] * LOGICAL[1] / wh)

    def click_map(self, pos):
        best, bd = None, CELL * 2.0
        for d in self.sim.drones:
            dd = math.hypot(sx(d.x) - pos[0], sy(d.y) - pos[1])
            if dd < bd:
                best, bd = d.id, dd
        self.selected = best

    def run(self, max_frames=None):
        frames = 0
        running = True
        while running:
            dt = min(0.1, self.clock.tick(60) / 1000)
            self.time += dt
            mouse = self.to_logical(pygame.mouse.get_pos())
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    k = e.key
                    if k == pygame.K_SPACE:
                        self.toggle_play()
                    elif k == pygame.K_s:
                        self.step_once_paused()
                    elif k == pygame.K_r:
                        self.reset()
                    elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        self.change_speed(1)
                    elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        self.change_speed(-1)
                    elif k == pygame.K_ESCAPE:
                        self.selected = None
                    elif k == pygame.K_p:
                        self.screenshot()
                    elif k == pygame.K_m:
                        self.switch_model()
                    elif k == pygame.K_l:
                        self.cycle_ca_layer()
                    elif pygame.K_1 <= k <= pygame.K_8:
                        i = k - pygame.K_1
                        if i < len(self.sim.drones):
                            self.select(i)
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    p = self.to_logical(e.pos)
                    if not self.panel.click(p):
                        if MAP_X <= p[0] < MAP_X + MAP_PX and MAP_Y <= p[1] < MAP_Y + MAP_PX:
                            self.click_map(p)

            # advance the model
            if self.playing and not self.sim.over:
                self.acc += dt * self.speed
                n = int(self.acc)
                self.acc -= n
                for _ in range(min(n, 40)):
                    self.step_once()
            alpha = self.acc if (self.playing and self.speed <= 60 and not self.sim.over) else 1.0

            self.cov_timer += dt
            if self.cov_timer > 0.2:
                self.cov_timer = 0
                self.update_coverage()
            self.ca_timer += dt
            if self.ca_timer > 0.12:
                self.ca_timer = 0
                self.update_ca_overlay()

            self.screen.fill((8, 10, 14))
            self.draw_map(dt, alpha)
            self.panel.draw(self.screen, self, mouse)
            if self.window.get_size() == LOGICAL:
                self.window.blit(self.screen, (0, 0))
            else:
                self.window.blit(pygame.transform.smoothscale(self.screen, self.window.get_size()), (0, 0))
            pygame.display.flip()

            frames += 1
            if max_frames and frames >= max_frames:
                running = False
        pygame.quit()


if __name__ == "__main__":
    App().run()
