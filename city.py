"""
city.py - draws the static city once per reset (visual only - the ABM never reads this).

Two layers are produced:
  ground : dusty streets, roads, park, base pad, building shadows
  city   : (transparent) rubble, 2.5D buildings, trees, cars, props, labels
The swept-area tint is drawn between them so it never covers the rooftops.
"""
import math
import random

import pygame

from sim import MIN, MAX, W

R = random.Random(7)          # visual randomness only (never touches the model)


def rnd(a, b):
    return a + R.random() * (b - a)


def jitter(c, amt):
    return tuple(max(0, min(255, int(v + rnd(-amt, amt)))) for v in c[:3])


def mix(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1[:3], c2[:3]))


BUILDING_HEIGHT = {"highrise": 24, "hospital": 13, "residential": 8, "warehouse": 6.5}
ROOF = {"highrise": (78, 88, 102), "hospital": (205, 208, 206),
        "residential": (158, 84, 62), "warehouse": (122, 120, 112)}
WALL = {"highrise": (52, 78, 108), "hospital": (178, 182, 180),
        "residential": (176, 146, 112), "warehouse": (98, 100, 96)}
WINDOW = {"highrise": (120, 170, 210), "hospital": (70, 110, 140),
          "residential": (60, 66, 74), "warehouse": (70, 78, 84)}
EXTRUDE = 0.11                # screen offset (in cells) per metre of height


class CityLayers:
    def __init__(self, sim, cell, fonts):
        self.sim, self.C = sim, cell
        self.px = W * cell
        self.fonts = fonts
        self.ground = pygame.Surface((self.px, self.px))
        self.city = pygame.Surface((self.px, self.px), pygame.SRCALPHA)
        self.compute_heights()
        self.draw_ground()
        self.draw_shadows()
        self.draw_rubble()
        self.draw_buildings()
        self.draw_park_props()
        self.draw_roadside()
        self.draw_base()
        self.draw_labels()

    # ------------------------------------------------------------ helpers
    def gx(self, x):            # world x -> layer px (left edge of the cell)
        return (x - MIN) * self.C

    def gy(self, y):            # world y -> layer px (top edge of the cell)
        return (MAX - y) * self.C

    def cx(self, x):
        return (x - MIN + 0.5) * self.C

    def cy(self, y):
        return (MAX - y + 0.5) * self.C

    def wrect(self, x0, y0, x1, y1):
        """Rectangle in world coordinates (cell-edge values like -2.5)."""
        C = self.C
        return pygame.Rect(round((x0 - (MIN - 0.5)) * C), round(((MAX + 0.5) - y1) * C),
                           round((x1 - x0) * C), round((y1 - y0) * C))

    def lift(self, x, y):
        """Screen-space upward offset of a cell's roof (2.5D extrusion)."""
        return self.height_at(x, y) * EXTRUDE * self.C

    def height_at(self, x, y):
        if not (MIN <= x <= MAX and MIN <= y <= MAX):
            return 0.0
        return self.heights[x - MIN][y - MIN]

    # ------------------------------------------------------------ heights
    def compute_heights(self):
        sim = self.sim
        self.heights = [[0.0] * W for _ in range(W)]
        self.types = [[None] * W for _ in range(W)]
        self.collapsed = [[False] * W for _ in range(W)]
        for b in sim.buildings:
            H = BUILDING_HEIGHT[b.type]
            dmax = math.hypot(2 * b.hw, 2 * b.hh)
            for x in range(b.cx - b.hw, b.cx + b.hw + 1):
                for y in range(b.cy - b.hh, b.cy + b.hh + 1):
                    if not (MIN <= x <= MAX and MIN <= y <= MAX):
                        continue
                    if sim.owner[x - MIN][y - MIN] != b.id:
                        continue
                    inner = abs(x - b.cx) <= b.hw - 2 and abs(y - b.cy) <= b.hh - 2
                    h = H + (7 if b.type == "highrise" and inner else 0)
                    if b.collapsed:
                        d = math.hypot(x - b.rubble[0], y - b.rubble[1])
                        f = min(1, max(0.05, d / dmax * 1.6 - 0.15 + rnd(-0.18, 0.18)))
                        if R.random() < 0.07:
                            f *= 0.4
                        h = max(0.6, h * f)
                        self.collapsed[x - MIN][y - MIN] = f < 0.55
                    self.heights[x - MIN][y - MIN] = h
                    self.types[x - MIN][y - MIN] = b.type

    # ------------------------------------------------------------ ground
    def draw_ground(self):
        g, C, PX = self.ground, self.C, self.px
        base = (128, 120, 104)
        g.fill(base)

        # soft patches: a tiny random image blown up smoothly
        n = 34
        small = pygame.Surface((n, n))
        for i in range(n):
            for j in range(n):
                small.set_at((i, j), jitter(base, 16))
        big = pygame.transform.smoothscale(small, (PX, PX))
        big.set_alpha(170)
        g.blit(big, (0, 0))
        for _ in range(16000):                       # grit
            c = jitter(R.choice([(70, 64, 56), (170, 160, 140), (110, 100, 86)]), 12)
            s = R.choice((1, 1, 2))
            pygame.draw.rect(g, c, (rnd(0, PX), rnd(0, PX), s, s))

        # paved lots
        for lx in range(MIN, MAX, 16):
            for ly in range(MIN, MAX, 16):
                lot = pygame.Surface((6 * C, 6 * C), pygame.SRCALPHA)
                lot.fill((165, 160, 150, 45))
                g.blit(lot, self.wrect(lx + 1, ly + 1, lx + 7, ly + 7).topleft)

        # side streets
        for v in range(MIN, MAX + 1):
            if v % 16 == 8:
                pygame.draw.rect(g, (82, 82, 84), self.wrect(v - 0.7, MIN - 0.5, v + 0.7, MAX + 0.5))
                pygame.draw.rect(g, (82, 82, 84), self.wrect(MIN - 0.5, v - 0.7, MAX + 0.5, v + 0.7))

        # main highways
        for r in (self.wrect(-3.5, MIN - 0.5, 3.5, MAX + 0.5), self.wrect(MIN - 0.5, -3.5, MAX + 0.5, 3.5)):
            pygame.draw.rect(g, (168, 164, 154), r)
        for v in range(MIN, MAX + 1):                # sidewalk slabs
            for s in (-3, 3):
                pygame.draw.rect(g, (150, 146, 136), (self.gx(s), self.gy(v), C, C), 1)
                pygame.draw.rect(g, (150, 146, 136), (self.gx(v), self.gy(s), C, C), 1)
        asphalt = [self.wrect(-2.5, MIN - 0.5, 2.5, MAX + 0.5), self.wrect(MIN - 0.5, -2.5, MAX + 0.5, 2.5)]
        for r in asphalt:
            pygame.draw.rect(g, (58, 60, 64), r)
        for _ in range(9000):
            r = R.choice(asphalt)
            c = jitter(R.choice([(40, 40, 44), (90, 90, 94)]), 8)
            pygame.draw.rect(g, c, (rnd(r.left, r.right), rnd(r.top, r.bottom), 1, 1))
        # lane edges and dashed centre line
        for s in (-2.2, 2.2):
            for a, b in ((MIN - 0.5, -5.5), (5.5, MAX + 0.5)):
                r1 = self.wrect(s - 0.05, a, s + 0.05, b)
                r2 = self.wrect(a, s - 0.05, b, s + 0.05)
                pygame.draw.rect(g, (215, 215, 210), r1.inflate(1, 0))
                pygame.draw.rect(g, (215, 215, 210), r2.inflate(0, 1))
        for v in range(MIN, MAX + 1, 2):
            if abs(v) <= 5:
                continue
            pygame.draw.rect(g, (232, 186, 48), self.wrect(-0.09, v - 0.5, 0.09, v + 0.5).inflate(1, 0))
            pygame.draw.rect(g, (232, 186, 48), self.wrect(v - 0.5, -0.09, v + 0.5, 0.09).inflate(0, 1))
        k = -2.2
        while k <= 2.0:                              # zebra crossings
            for s in (4.5, -4.5):
                pygame.draw.rect(g, (228, 228, 222), self.wrect(k, s - 0.9, k + 0.32, s + 0.9))
                pygame.draw.rect(g, (228, 228, 222), self.wrect(s - 0.9, k, s + 0.9, k + 0.32))
            k += 0.6

        # earthquake fissures
        for x0, y0, h0 in ((MIN + 4, MAX - 2, 135), (MAX - 3, MAX - 20, 225), (-10, -6, 200)):
            x, y, h = self.cx(x0), self.cy(y0), h0
            for _ in range(150):
                nx = x + math.sin(math.radians(h)) * C * 0.7
                ny = y - math.cos(math.radians(h)) * C * 0.7
                pygame.draw.line(g, (28, 22, 18), (x, y), (nx, ny), R.choice((2, 3, 3, 4)))
                if R.random() < 0.08:
                    pygame.draw.line(g, (40, 32, 26), (nx, ny), (nx + rnd(-25, 25), ny + rnd(-25, 25)), 1)
                x, y = nx, ny
                h += rnd(-25, 25)
                if not (0 < x < PX and 0 < y < PX):
                    h += 90

        # city park
        px0, px1, py0, py1 = MAX - 18, MAX - 2, MIN + 2, MIN + 18
        pygame.draw.rect(g, (44, 86, 46), self.wrect(px0 - 0.5, py0 - 0.5, px1 + 0.5, py1 + 0.5))
        inner = self.wrect(px0 + 0.5, py0 + 0.5, px1 - 0.5, py1 - 0.5)
        pygame.draw.rect(g, (72, 122, 62), inner)
        for _ in range(6000):
            c = jitter(R.choice([(48, 96, 44), (108, 150, 80), (90, 130, 64)]), 10)
            pygame.draw.rect(g, c, (rnd(inner.left, inner.right), rnd(inner.top, inner.bottom), 2, 2))
        g.set_clip(inner)
        pygame.draw.line(g, (176, 156, 116), (self.cx(px0), self.cy(py0)), (self.cx(px1), self.cy(py1)), int(C * 0.9))
        g.set_clip(None)
        pond = (self.cx(MAX - 6), self.cy(MIN + 7))
        pygame.draw.circle(g, (160, 148, 110), pond, 3.2 * C)
        for i, col in enumerate([(40, 92, 120), (44, 102, 132), (52, 116, 148)]):
            pygame.draw.circle(g, col, pond, (2.5 - i * 0.6) * C)
        pygame.draw.ellipse(g, (120, 170, 196), (pond[0] - C, pond[1] - C * 1.4, C * 1.4, C * 0.5))

        # dust around the collapse sites
        for rx, ry in self.sim.rubble_sites:
            self.radial(g, (150, 136, 116), (self.cx(rx), self.cy(ry)), 6 * C, 200)
        for fx, fy in self.sim.fire_sites:
            self.radial(g, (22, 18, 15), (self.cx(fx), self.cy(fy)), 5 * C, 190)
        for _ in range(700):
            c = jitter((95, 85, 75), 25)
            pygame.draw.rect(g, c, (rnd(0, PX), rnd(0, PX), R.choice((2, 3, 4)), R.choice((1, 2, 3))))

    def radial(self, surf, color, centre, radius, alpha):
        """Soft round blob (concentric alpha circles)."""
        r = int(radius)
        tmp = pygame.Surface((2 * r, 2 * r), pygame.SRCALPHA)
        steps = 14
        for i in range(steps):
            rr = r * (1 - i / steps)
            a = int(alpha * (i + 1) / steps * 0.25)
            pygame.draw.circle(tmp, (*color, a), (r, r), rr)
        surf.blit(tmp, (centre[0] - r, centre[1] - r))

    # ------------------------------------------------------------ shadows
    def draw_shadows(self):
        """Sun from the north-west: every building cell casts a shadow to the south-east."""
        C = self.C
        sh = pygame.Surface((self.px, self.px))
        sh.fill((255, 0, 255))
        sh.set_colorkey((255, 0, 255))
        for i in range(W):
            for j in range(W):
                h = self.heights[i][j]
                if h <= 0:
                    continue
                x0, y0 = i * C, (W - 1 - j) * C
                length = h * 0.16 * C
                steps = max(2, int(length / (C * 0.5)))
                for s in range(steps + 1):
                    t = s / steps
                    pygame.draw.rect(sh, (0, 0, 0), (x0 + length * 0.75 * t, y0 + length * 0.55 * t, C + 1, C + 1))
        sh.set_alpha(92)
        self.ground.blit(sh, (0, 0))

    # ------------------------------------------------------------ rubble
    def draw_rubble(self):
        s, C = self.city, self.C
        colors = [(141, 135, 126), (156, 149, 139), (111, 106, 99), (138, 106, 82), (164, 121, 90), (93, 88, 83)]
        for rx, ry in self.sim.rubble_sites:
            ox, oy = self.cx(rx) - 0.6 * C, self.cy(ry) - 0.6 * C
            # leaning floor slabs
            for _ in range(2):
                a = rnd(0, math.pi)
                w, h = rnd(2.2, 3.4) * C, rnd(1.4, 2.0) * C
                cxp, cyp = ox + rnd(-0.6, 0.6) * C, oy + rnd(-0.6, 0.6) * C
                pts = [(cxp + math.cos(a) * dx - math.sin(a) * dy, cyp + math.sin(a) * dx + math.cos(a) * dy)
                       for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]
                pygame.draw.polygon(s, (40, 38, 36), [(x + 3, y + 3) for x, y in pts])
                pygame.draw.polygon(s, (146, 140, 132), pts)
                pygame.draw.polygon(s, (110, 106, 100), pts, 2)
                for k in range(1, 4):                 # crack lines
                    p, q = pts[0], pts[1]
                    t = k / 4
                    pygame.draw.line(s, (100, 96, 90), (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t),
                                     (pts[3][0] + (pts[2][0] - pts[3][0]) * t, pts[3][1] + (pts[2][1] - pts[3][1]) * t), 1)
            # chunks: bigger near the centre of the pile
            for _ in range(150):
                a, r = rnd(0, 2 * math.pi), (R.random() ** 0.8) * 3.4 * C
                x, y = ox + math.cos(a) * r, oy + math.sin(a) * r
                size = rnd(0.15, 0.55) * C * (1.3 - r / (3.4 * C) * 0.6)
                rot = rnd(0, math.pi)
                pts = [(x + math.cos(rot + k * math.pi / 2 + rnd(-0.3, 0.3)) * size,
                        y + math.sin(rot + k * math.pi / 2 + rnd(-0.3, 0.3)) * size) for k in range(4)]
                col = jitter(R.choice(colors), 10)
                pygame.draw.polygon(s, mix(col, (0, 0, 0), 0.55), [(px + 1.5, py + 1.5) for px, py in pts])
                pygame.draw.polygon(s, col, pts)
                pygame.draw.line(s, mix(col, (255, 255, 255), 0.25), pts[0], pts[1], 1)
            for _ in range(10):                       # rebar
                x, y = ox + rnd(-2, 2) * C, oy + rnd(-2, 2) * C
                a = rnd(0, 2 * math.pi)
                pygame.draw.line(s, (110, 62, 36), (x, y), (x + math.cos(a) * C * 0.9, y + math.sin(a) * C * 0.9), 1)

    # ------------------------------------------------------------ buildings (2.5D)
    def draw_buildings(self):
        s, C = self.city, self.C
        cells = [(i, j) for i in range(W) for j in range(W) if self.heights[i][j] > 0]
        cells.sort(key=lambda c: (-c[1], c[0]))            # north first, so nearer walls overlap
        for i, j in cells:
            h, t = self.heights[i][j], self.types[i][j]
            x0, y0 = i * C, (W - 1 - j) * C
            o = h * EXTRUDE * C
            broken = self.collapsed[i][j]

            # south wall (the face we see), with window rows
            wall = WALL[t] if not broken else mix(WALL[t], (90, 80, 70), 0.5)
            wall_rect = pygame.Rect(x0, y0 - o + C, C, o)
            pygame.draw.rect(s, wall, (x0, y0 - o, C, C + o))
            if not broken and o > 4:
                step = max(3, int(1.5 * EXTRUDE * C * 1.4))
                yy = wall_rect.top + 2
                while yy < wall_rect.bottom - 2:
                    if t == "warehouse":
                        pygame.draw.line(s, mix(wall, (255, 255, 255), 0.12), (x0 + 2, yy), (x0 + 2, yy + step - 1), 1)
                    else:
                        lit = R.random()
                        wc = WINDOW[t] if lit > 0.12 else (25, 25, 28)
                        if t == "highrise":
                            wc = mix(wc, (255, 255, 255), rnd(0, 0.25))
                        pygame.draw.rect(s, wc, (x0 + 2, yy, C - 4, max(1, step // 2)))
                    yy += step
            pygame.draw.line(s, mix(wall, (0, 0, 0), 0.35), (x0, y0 - o + C), (x0, y0 + C - 1), 1)

            # roof
            roof = ROOF[t]
            roof = mix(roof, (255, 255, 255), min(0.18, h / 160))            # taller = more sunlit
            if broken:
                roof = mix(roof, (120, 104, 88), 0.55)
            rr = pygame.Rect(x0, y0 - o, C, C)
            pygame.draw.rect(s, jitter(roof, 5), rr)
            if t == "residential" and not broken:
                for k in range(0, C, 4):
                    pygame.draw.line(s, mix(roof, (0, 0, 0), 0.22), (rr.left, rr.top + k), (rr.right - 1, rr.top + k), 1)
            elif t == "warehouse" and not broken:
                for k in range(0, C, 3):
                    pygame.draw.line(s, mix(roof, (255, 255, 255), 0.12), (rr.left + k, rr.top), (rr.left + k, rr.bottom - 1), 1)
            elif t == "highrise" and not broken and (i + j) % 2 == 0:
                pygame.draw.rect(s, mix(roof, (150, 190, 230), 0.25), rr.inflate(-4, -4))
            if broken:
                for _ in range(2):
                    pygame.draw.line(s, (60, 52, 46), (rr.left + rnd(0, C), rr.top + rnd(0, C)),
                                     (rr.left + rnd(0, C), rr.top + rnd(0, C)), 1)
            # parapet edge where the neighbour is lower
            edge = mix(roof, (0, 0, 0), 0.35)
            for (di, dj), (p, q) in (((1, 0), (rr.topright, rr.bottomright)), ((-1, 0), (rr.topleft, rr.bottomleft)),
                                     ((0, 1), (rr.topleft, rr.topright)), ((0, -1), (rr.bottomleft, rr.bottomright))):
                ni, nj = i + di, j + dj
                nh = self.heights[ni][nj] if 0 <= ni < W and 0 <= nj < W else 0
                if abs(nh - h) > 0.5:
                    pygame.draw.line(s, edge, (p[0] - (1 if di == 1 else 0), p[1] - (1 if dj == -1 else 0)),
                                     (q[0] - (1 if di == 1 else 0), q[1] - (1 if dj == -1 else 0)), 1)

        # rooftop clutter on the tall parts
        for b in self.sim.buildings:
            H = BUILDING_HEIGHT[b.type]
            tall = [(x, y) for x in range(b.cx - b.hw + 1, b.cx + b.hw)
                    for y in range(b.cy - b.hh + 1, b.cy + b.hh) if self.height_at(x, y) > H * 0.85]
            for _ in range(min(3, len(tall))):
                x, y = R.choice(tall)
                lx, ly = self.cx(x), self.cy(y) - self.lift(x, y)
                w, hh = rnd(0.6, 1.1) * C, rnd(0.5, 0.9) * C
                pygame.draw.rect(s, (40, 40, 44), (lx - w / 2 + 2, ly - hh / 2 + 2, w, hh))
                pygame.draw.rect(s, (150, 156, 162), (lx - w / 2, ly - hh / 2, w, hh))
                pygame.draw.rect(s, (110, 116, 122), (lx - w / 2, ly - hh / 2, w, hh), 1)
            if b.type == "hospital":
                x, y = b.cx - b.hw + 2, b.cy + b.hh - 2
                lx, ly = self.cx(x), self.cy(y) - self.lift(x, y)
                pygame.draw.rect(s, (216, 38, 47), (lx - 1.2 * C, ly - 0.4 * C, 2.4 * C, 0.8 * C))
                pygame.draw.rect(s, (216, 38, 47), (lx - 0.4 * C, ly - 1.2 * C, 0.8 * C, 2.4 * C))

    # ------------------------------------------------------------ park, trees, tents
    def draw_park_props(self):
        s, C = self.city, self.C
        spots = [(x, y) for x in range(MAX - 17, MAX - 3) for y in range(MIN + 3, MIN + 17)
                 if math.hypot(x - (MAX - 6), y - (MIN + 7)) > 3.6
                 and abs((x - (MAX - 10)) - (y - (MIN + 10))) > 1.5]
        R.shuffle(spots)
        tents, trees = spots[:6], spots[6:24]
        for x, y in trees:
            px, py = self.cx(x) + rnd(-3, 3), self.cy(y) + rnd(-3, 3)
            r = rnd(0.75, 1.15) * C
            shadow = pygame.Surface((int(r * 3), int(r * 3)), pygame.SRCALPHA)
            pygame.draw.ellipse(shadow, (0, 0, 0, 80), (0, 0, r * 2.4, r * 1.8))
            s.blit(shadow, (px - r * 0.6, py - r * 0.4))
            base = jitter(R.choice([(52, 98, 46), (62, 112, 52), (44, 86, 42)]), 8)
            pygame.draw.circle(s, mix(base, (0, 0, 0), 0.35), (px, py), r)
            for _ in range(5):
                pygame.draw.circle(s, jitter(base, 10), (px + rnd(-r / 3, r / 3), py + rnd(-r / 3, r / 3)), r * rnd(0.45, 0.7))
            pygame.draw.circle(s, mix(base, (255, 255, 210), 0.3), (px - r * 0.3, py - r * 0.3), r * 0.35)
        for k, (x, y) in enumerate(tents):
            px, py = self.cx(x), self.cy(y)
            col = [(240, 240, 236), (59, 123, 216), (224, 122, 42)][k % 3]
            h = 0.75 * C
            pts = [(px, py - h), (px + h, py), (px, py + h), (px - h, py)]
            pygame.draw.polygon(s, (0, 0, 0, 70), [(a + 3, b + 3) for a, b in pts])
            pygame.draw.polygon(s, col, pts)
            pygame.draw.polygon(s, mix(col, (0, 0, 0), 0.25), [pts[1], pts[2], pts[3]])
            pygame.draw.line(s, mix(col, (0, 0, 0), 0.45), pts[0], pts[2], 1)

    # ------------------------------------------------------------ cars, street lights
    def draw_roadside(self):
        s, C = self.city, self.C
        spots = []
        for v in range(MIN + 1, MAX):
            if abs(v) <= 7:
                continue
            for side in (-3, 3):
                spots.append((v, side, 90))
                spots.append((side, v, 0))
        R.shuffle(spots)
        colors = [(143, 42, 42), (47, 77, 128), (200, 200, 204), (58, 58, 62), (180, 148, 64), (109, 122, 106)]
        placed = 0
        for x, y, h in spots:
            if placed >= 14:
                break
            if x < MIN + 12 and y < MIN + 12:
                continue
            placed += 1
            car = pygame.Surface((int(C * 1.0), int(C * 2.0)), pygame.SRCALPHA)
            col = R.choice(colors)
            pygame.draw.rect(car, col, car.get_rect(), border_radius=3)
            pygame.draw.rect(car, (28, 30, 34), (2, int(C * 0.55), int(C) - 4, int(C * 0.8)), border_radius=2)
            pygame.draw.rect(car, mix(col, (255, 255, 255), 0.3), (2, 2, int(C) - 4, 3))
            if R.random() < 0.3:                        # dust / damage
                pygame.draw.circle(car, (120, 110, 95), (rnd(2, C - 2), rnd(4, 2 * C - 4)), C * 0.3)
            angle = -(h + R.choice((0, 180)) + rnd(-25, 25))
            rot = pygame.transform.rotozoom(car, angle, 1)
            shadow = rot.copy()
            shadow.fill((0, 0, 0, 90), special_flags=pygame.BLEND_RGBA_MULT)
            pos = (self.cx(x) - rot.get_width() / 2, self.cy(y) - rot.get_height() / 2)
            s.blit(shadow, (pos[0] + 2, pos[1] + 2))
            s.blit(rot, pos)
        for v in range(MIN + 4, MAX - 3, 8):
            if abs(v) < 6:
                continue
            for x, y in ((3.6, v), (-3.6, v), (v, 3.6), (v, -3.6)):
                if x < MIN + 12 and y < MIN + 12:
                    continue
                px, py = self.cx(x), self.cy(y)
                to_road = (-math.copysign(1, x), 0) if abs(x) == 3.6 else (0, math.copysign(1, y))
                fallen = R.random() < 0.2
                length = C * (3.0 if fallen else 1.0)
                ang = math.atan2(to_road[1], to_road[0]) + (rnd(0.6, 2.4) if fallen else 0)
                ex, ey = px + math.cos(ang) * length, py + math.sin(ang) * length
                pygame.draw.line(s, (50, 50, 52), (px + 1, py + 1), (ex + 1, ey + 1), 2)
                pygame.draw.line(s, (120, 124, 128), (px, py), (ex, ey), 2)
                pygame.draw.circle(s, (220, 220, 210), (ex, ey), 2)

    # ------------------------------------------------------------ incident base
    def draw_base(self):
        g, s, C = self.ground, self.city, self.C
        sim = self.sim
        pad = self.wrect(MIN - 0.5, MIN - 0.5, MIN + 10.5, MIN + 10.5)
        pygame.draw.rect(g, (140, 144, 148), pad)
        for _ in range(1500):
            pygame.draw.rect(g, jitter((140, 144, 148), 14), (rnd(pad.left, pad.right), rnd(pad.top, pad.bottom), 2, 2))
        # hazard stripes on the open sides (north and east)
        border = [self.wrect(MIN - 0.5, MIN + 9.9, MIN + 10.5, MIN + 10.5), self.wrect(MIN + 9.9, MIN - 0.5, MIN + 10.5, MIN + 10.5)]
        for r in border:
            g.set_clip(r)
            for k in range(-pad.height, pad.width + pad.height, 12):
                col = (235, 190, 45) if (k // 12) % 2 else (28, 28, 30)
                pygame.draw.polygon(g, col, [(pad.left + k, pad.bottom), (pad.left + k + 12, pad.bottom),
                                             (pad.left + k + 12 + pad.height, pad.top), (pad.left + k + pad.height, pad.top)])
        g.set_clip(None)
        bx, by = self.cx(sim.base[0]), self.cy(sim.base[1])
        pygame.draw.circle(g, (235, 190, 45), (bx, by), 4 * C, 3)
        h_font = self.fonts["huge"]
        img = h_font.render("H", True, (240, 240, 245))
        g.blit(img, img.get_rect(center=(bx, by)))
        for k in range(6):                                # charging pads
            a = k / 6 * 2 * math.pi
            pygame.draw.circle(g, (67, 198, 255), (bx + math.cos(a) * 1.5 * C, by + math.sin(a) * 1.5 * C), C * 0.55, 2)
        # command tent, generator, mast
        tent = self.wrect(MIN + 0.3, MIN + 7.5, MIN + 3.7, MIN + 9.7)
        pygame.draw.rect(s, (0, 0, 0, 80), tent.move(3, 3))
        pygame.draw.rect(s, (93, 107, 74), tent, border_radius=3)
        pygame.draw.line(s, (70, 82, 55), tent.midleft, tent.midright, 2)
        gen = self.wrect(MIN + 7.8, MIN + 8, MIN + 9.2, MIN + 9)
        pygame.draw.rect(s, (0, 0, 0, 80), gen.move(2, 2))
        pygame.draw.rect(s, (201, 162, 39), gen, border_radius=2)

    # ------------------------------------------------------------ map labels
    def draw_labels(self):
        f = self.fonts["tiny"]
        sim, C = self.sim, self.C

        def tag(text, x, y):
            img = f.render(text, True, (235, 238, 242))
            box = img.get_rect(center=(x, y)).inflate(10, 4)
            pygame.draw.rect(self.city, (12, 16, 22, 170), box, border_radius=6)
            self.city.blit(img, img.get_rect(center=(x, y)))

        tag("COMMAND BASE", self.cx(MIN + 5), self.cy(MIN + 10.2) + 2)
        tag("EVACUATION PARK", self.cx(MAX - 10), self.cy(MIN + 18.6))
        hx, hy = sim.hospital
        tag("AMBULANCE STAGING", self.cx(hx), self.cy(hy) + C * 1.6)
