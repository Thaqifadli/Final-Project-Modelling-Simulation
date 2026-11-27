"""
ui.py - the side panel (immediate-mode: every frame we draw widgets and remember
where they are, so a click can be matched to the widget under the mouse).
"""
import pygame

BG = (14, 18, 24)
CARD = (24, 30, 38)
CARD_HI = (34, 42, 52)
LINE = (44, 52, 62)
TEXT = (232, 237, 242)
MUTED = (148, 160, 173)
ACCENT = (63, 208, 255)
OK = (16, 185, 129)
BAD = (239, 68, 68)
WARN = (242, 165, 22)

STATUS_COL = {"search": (125, 211, 252), "investigate": (252, 165, 165), "return": (253, 230, 138),
              "charging": (147, 197, 253), "dead": (156, 163, 175)}
EVENT_COL = {"found": OK, "rescued": (34, 195, 230), "lost": BAD, "call": (255, 77, 77), "crash": (156, 163, 175),
             "return": WARN, "dispatch": (248, 113, 113), "milestone": (167, 139, 250), "mission": TEXT}


class Panel:
    def __init__(self, fonts, rect):
        self.f = fonts
        self.rect = pygame.Rect(rect)
        self.hits = []          # (rect, callback) registered during draw

    # ------------------------------------------------------------ widgets
    def text(self, surf, txt, pos, font="body", color=TEXT, anchor="topleft"):
        img = self.f[font].render(str(txt), True, color)
        r = img.get_rect(**{anchor: pos})
        surf.blit(img, r)
        return r

    def button(self, surf, rect, label, cb, primary=False, active=False):
        rect = pygame.Rect(rect)
        hover = rect.collidepoint(self.mouse)
        col = (30, 160, 210) if primary else (CARD_HI if hover else CARD)
        if primary and hover:
            col = (50, 185, 235)
        pygame.draw.rect(surf, col, rect, border_radius=8)
        pygame.draw.rect(surf, ACCENT if active else LINE, rect, 1, border_radius=8)
        self.text(surf, label, rect.center, "bold", (6, 20, 28) if primary else TEXT, "center")
        self.hits.append((rect, cb))

    def toggle(self, surf, pos, label, value, cb):
        x, y = pos
        box = pygame.Rect(x, y + 2, 14, 14)
        pygame.draw.rect(surf, ACCENT if value else CARD, box, border_radius=4)
        pygame.draw.rect(surf, ACCENT if value else LINE, box, 1, border_radius=4)
        if value:
            pygame.draw.lines(surf, (6, 20, 28), False, [(x + 3, y + 9), (x + 6, y + 12), (x + 11, y + 5)], 2)
        r = self.text(surf, label, (x + 20, y + 1), "small", TEXT if value else MUTED)
        self.hits.append((box.union(r).inflate(4, 4), cb))

    def stepper(self, surf, rect, label, value, dec, inc):
        rect = pygame.Rect(rect)
        self.text(surf, label, (rect.x, rect.centery), "small", MUTED, "midleft")
        b2 = pygame.Rect(rect.right - 22, rect.y, 22, rect.h)
        b1 = pygame.Rect(rect.right - 92, rect.y, 22, rect.h)
        for b, sym, cb in ((b1, "-", dec), (b2, "+", inc)):
            pygame.draw.rect(surf, CARD_HI if b.collidepoint(self.mouse) else CARD, b, border_radius=6)
            self.text(surf, sym, b.center, "bold", TEXT, "center")
            self.hits.append((b, cb))
        self.text(surf, value, (rect.right - 46, rect.centery), "mono", ACCENT, "center")

    def header(self, surf, txt, pos):
        return self.text(surf, txt.upper(), pos, "tiny", MUTED)

    def bar(self, surf, rect, frac, col):
        rect = pygame.Rect(rect)
        pygame.draw.rect(surf, (40, 46, 56), rect, border_radius=3)
        if frac > 0:
            r = rect.copy()
            r.w = max(2, int(rect.w * min(1, frac)))
            pygame.draw.rect(surf, col, r, border_radius=3)

    def click(self, pos):
        for r, cb in reversed(self.hits):
            if r.collidepoint(pos):
                cb()
                return True
        return False

    # ------------------------------------------------------------ the panel
    def draw(self, surf, app, mouse):
        self.mouse = mouse
        self.hits = []
        sim, m = app.sim, app.sim.m
        R = self.rect
        x0, w = R.x, R.w
        pygame.draw.rect(surf, BG, R, border_radius=14)
        pygame.draw.rect(surf, LINE, R, 1, border_radius=14)
        x, y = x0 + 16, R.y + 14
        iw = w - 32

        # ---- title
        self.logo(surf, (x + 12, y + 14))
        self.text(surf, "Drone Swarm SAR", (x + 32, y), "title")
        sub = "Hybrid ABM + Cellular Automata" if app.model == "CA" else "Agent-Based Model"
        self.text(surf, sub + "  ·  Earthquake response", (x + 32, y + 22), "tiny", MUTED)
        badge = self.f["bold"].render(app.model, True, (6, 20, 28))
        br = badge.get_rect(topright=(R.right - 18, y + 4)).inflate(14, 6)
        pygame.draw.rect(surf, (167, 139, 250) if app.model == "CA" else ACCENT, br, border_radius=10)
        surf.blit(badge, badge.get_rect(center=br.center))
        if not app.locked:
            self.hits.append((br, app.switch_model))
        y += 46

        # ---- status pill
        pill = pygame.Rect(x, y, iw, 30)
        pygame.draw.rect(surf, CARD, pill, border_radius=15)
        dot_col = OK if not sim.over else (ACCENT if "Complete" in sim.status else BAD)
        if not sim.over and (app.time * 2) % 1 < 0.5:
            pygame.draw.circle(surf, (*dot_col, ), (x + 16, y + 15), 7, 1)
        pygame.draw.circle(surf, dot_col, (x + 16, y + 15), 4)
        self.text(surf, sim.status, (x + 30, y + 15), "bold", TEXT, "midleft")
        self.text(surf, f"T+{sim.tick}", (pill.right - 14, y + 15), "mono", ACCENT, "midright")
        y += 40

        # ---- controls
        self.button(surf, (x, y, 82, 30), "Pause" if app.playing else "Play", app.toggle_play, primary=True)
        self.button(surf, (x + 88, y, 56, 30), "Step", app.step_once_paused)
        self.button(surf, (x + 150, y, 60, 30), "Reset", app.reset)
        sx = x + 226
        self.text(surf, "Speed", (sx, y + 15), "small", MUTED, "midleft")
        self.button(surf, (sx + 46, y, 28, 30), "-", lambda: app.change_speed(-1))
        self.text(surf, f"{app.speed} t/s", (sx + 113, y + 15), "mono", TEXT, "center")
        self.button(surf, (sx + 152, y, 28, 30), "+", lambda: app.change_speed(1))
        self.button(surf, (R.right - 16 - 60, y, 60, 30), "Snap", app.screenshot)
        y += 40

        # ---- KPI tiles
        tw = (iw - 24) // 4
        tiles = [("Located", f"{m['found']}", f"/{len(sim.survivors)}", f"{m['critical_found']} critical", TEXT),
                 ("Rescued", f"{m['rescued']}", "", f"{m['critical_rescued']} critical", OK),
                 ("Lost", f"{m['lost']}", "", f"{m['critical_lost']} critical", BAD),
                 ("Coverage", f"{m['coverage']:.1f}", "%", None, TEXT)]
        for k, (lab, val, small, sub, col) in enumerate(tiles):
            r = pygame.Rect(x + k * (tw + 8), y, tw, 58)
            pygame.draw.rect(surf, CARD, r, border_radius=10)
            self.text(surf, lab, (r.x + 10, r.y + 6), "tiny", MUTED)
            vr = self.text(surf, val, (r.x + 10, r.y + 20), "big", col)
            if small:
                self.text(surf, small, (vr.right + 2, vr.bottom - 16), "small", MUTED)
            if sub:
                self.text(surf, sub, (r.x + 10, r.y + 42), "tiny", MUTED)
            else:
                self.bar(surf, (r.x + 10, r.y + 46, r.w - 20, 5), m["coverage"] / 100, ACCENT)
        y += 64

        # ---- chart + one legend row (chart lines, then map pins)
        self.chart(surf, pygame.Rect(x, y, iw, 62), sim)
        y += 66
        lx = x
        for lab, col in (("Coverage", ACCENT), ("Located", OK), ("Rescued", (229, 231, 235)), ("Lost", BAD)):
            pygame.draw.rect(surf, col, (lx, y + 6, 9, 3))
            r = self.text(surf, lab, (lx + 12, y), "tiny", MUTED)
            lx = r.right + 9
        lx += 6
        for kind, lab in (("critical", "Critical"), ("stable", "Stable"), ("found", "Tagged"),
                          ("rescued", "Saved"), ("lost", "Lost")):
            p = app.pins_small[kind]
            surf.blit(p, (lx, y - 2))
            r = self.text(surf, lab, (lx + p.get_width() + 2, y), "tiny", MUTED)
            lx = r.right + 7
        y += 20

        # ---- two columns
        top = y
        cw = (iw - 14) // 2
        # left: swarm
        self.header(surf, "Swarm" if app.model == "CA" else "Swarm  (click to inspect memory)", (x, y))
        y += 18
        total = len(sim.all_sectors) or 1
        for d in sim.drones:
            r = pygame.Rect(x, y, cw, 32)
            sel = app.selected == d.id
            pygame.draw.rect(surf, CARD_HI if sel or r.collidepoint(mouse) else CARD, r, border_radius=8)
            if sel:
                pygame.draw.rect(surf, ACCENT, r, 1, border_radius=8)
            pygame.draw.rect(surf, d.color, (r.x + 8, r.y + 8, 8, 8), border_radius=2)
            self.text(surf, d.name, (r.x + 22, r.y + 4), "bold", TEXT if d.status != "dead" else MUTED)
            chip = self.f["tiny"].render(d.status.upper(), True, STATUS_COL[d.status])
            cr = chip.get_rect(topright=(r.right - 8, r.y + 5))
            pygame.draw.rect(surf, (36, 44, 54), cr.inflate(10, 4), border_radius=8)
            surf.blit(chip, cr)
            pct = max(0, d.battery / sim.p["INITIAL_BATTERY"])
            self.bar(surf, (r.x + 8, r.y + 23, cw - 128, 5), pct, OK if pct > 0.3 else WARN)
            info = (f"{d.found_count} found · no memory" if app.model == "CA"
                    else f"{len(d.known) * 100 // total}% known · {d.found_count} found")
            self.text(surf, info, (r.right - 8, r.y + 17), "tiny", MUTED, "topright")
            self.hits.append((r, lambda i=d.id: app.select(i)))
            y += 35
        y += 4
        self.header(surf, "Ground teams", (x, y))
        y += 16
        for rsc in sim.rescuers:
            if rsc.target is None:
                st, col = "standby", MUTED
            elif rsc.on_scene > 0:
                st, col = f"treating {rsc.on_scene * 100 // sim.p['rescue_time']}%", OK
            else:
                st, col = f"en route · {rsc.target.priority}", (252, 165, 165)
            self.text(surf, rsc.name, (x, y), "small", TEXT)
            self.text(surf, st, (x + cw, y), "small", col, "topright")
            y += 17
        left_bottom = y

        # right: rules, view, scenario
        x2, y = x + cw + 14, top
        if app.model == "CA":
            self.header(surf, "Rules  (live)", (x2, y))
            y += 18
            for key, label in (("ca_active", "CA steering (stigmergy)"), ("REPULSION_ACTIVE", "Peer repulsion")):
                self.toggle(surf, (x2, y), label, app.rules[key], lambda k=key: app.flip_rule(k))
                y += 20
            self.button(surf, (x2, y + 2, cw, 24), f"CA layer: {app.ca_layer_name}  (L)", app.cycle_ca_layer)
            y += 30 + 30
        else:
            self.header(surf, "Agent rules  (live)", (x2, y))
            y += 18
            for key, label in (("memory_active", "Private memory"), ("comm_active", "Radio sharing"),
                               ("hotspots_active", "Hotspot beliefs"), ("adaptive_calls", "Adaptive help calls"),
                               ("REPULSION_ACTIVE", "Peer repulsion")):
                self.toggle(surf, (x2, y), label, app.rules[key], lambda k=key: app.flip_rule(k))
                y += 20
        y += 6
        self.header(surf, "View", (x2, y))
        y += 18
        views = (("beams", "Sensors"), ("trails", "Trails"), ("links", "Radio links"),
                 ("coverage", "Swept area"), ("pins", "Pins"), ("hidden", "Reveal hidden"))
        for k, (key, label) in enumerate(views):
            self.toggle(surf, (x2 + (k % 2) * (cw // 2), y + (k // 2) * 20), label, app.view[key],
                        lambda kk=key: app.flip_view(kk))
        y += 66
        self.header(surf, "Scenario  (on reset)", (x2, y))
        y += 18
        sc = app.scenario
        if not app.locked:
            self.stepper(surf, (x2, y, cw, 20), "Model (M)", app.model, app.switch_model, app.switch_model)
            y += 24
        for key, label, step, lo, hi in (("DRONE_COUNT", "Drones", 1, 1, 8), ("SURVIVOR_COUNT", "Survivors", 5, 5, 60),
                                         ("DETECTION_RADIUS", "Sensor radius", 0.5, 2, 8), ("seed", "Seed", 1, 0, 9999)):
            val = sc[key]
            self.stepper(surf, (x2, y, cw, 20), label, f"{val:g}",
                         lambda k=key, s=step, l=lo: app.set_scenario(k, max(l, sc[k] - s)),
                         lambda k=key, s=step, h=hi: app.set_scenario(k, min(h, sc[k] + s)))
            y += 24
        fc = sc["failure_chance"]
        self.stepper(surf, (x2, y, cw, 20), "Breakdown (live)", f"{fc * 100:g}%" if fc else "off",
                     lambda: app.change_breakdown(-1), lambda: app.change_breakdown(1))
        y += 24
        self.button(surf, (x2, y + 2, cw, 26), "Apply & reset", app.reset, primary=True)
        y = max(left_bottom, y + 34) + 6

        # ---- swarm stats
        pygame.draw.line(surf, LINE, (x, y), (x + iw, y))
        y += 8
        ms = lambda v: "–" if v < 0 else f"T+{v}"
        if app.model == "CA":
            first = [("Frontier cells", m.get("frontier_count", 0)),
                     ("Scented cells", int((sim.scent > 0).sum())),
                     ("Signal cells", int((sim.signal > sim.p["signal_threshold"]).sum()))]
        else:
            first = [("Help calls", m["help_calls"]), ("Radio exchanges", f"{m['messages']:,}"),
                     ("Avg knowledge", f"{m['avg_knowledge']:.0f}%")]
        stats = first + [("Redundant search", f"{m['redundancy']:.0f}%"),
                 ("50% swept", ms(m["coverage50"])), ("90% swept", ms(m["coverage90"])),
                 ("All located", ms(m["all_located"])), ("Drone failures", m["drone_failures"])]
        colw = iw // 4
        for k, (lab, val) in enumerate(stats):
            sx, sy = x + (k % 4) * colw, y + (k // 4) * 30
            self.text(surf, lab, (sx, sy), "tiny", MUTED)
            self.text(surf, val, (sx, sy + 13), "mono", TEXT)
        y += 62

        # ---- event log
        log_rect = pygame.Rect(x, y, iw, R.bottom - 12 - y)
        pygame.draw.rect(surf, CARD, log_rect, border_radius=10)
        self.text(surf, "EVENT LOG", (x + 10, y + 6), "tiny", MUTED)
        ly = y + 22
        for t, etype, msg in app.log_lines:
            if ly > log_rect.bottom - 16:
                break
            self.text(surf, f"T+{t}", (x + 10, ly), "monosmall", MUTED)
            pygame.draw.circle(surf, EVENT_COL.get(etype, TEXT), (x + 66, ly + 7), 3)
            self.text(surf, msg, (x + 76, ly), "small", TEXT)
            ly += 16

    def logo(self, surf, c):
        x, y = c
        for dx, dy in ((-7, -7), (7, -7), (-7, 7), (7, 7)):
            pygame.draw.circle(surf, ACCENT, (x + dx, y + dy), 4, 2)
        pygame.draw.line(surf, ACCENT, (x - 5, y - 5), (x + 5, y + 5), 2)
        pygame.draw.line(surf, ACCENT, (x + 5, y - 5), (x - 5, y + 5), 2)
        pygame.draw.rect(surf, ACCENT, (x - 3, y - 3, 6, 6), border_radius=1)

    def chart(self, surf, rect, sim):
        pygame.draw.rect(surf, CARD, rect, border_radius=10)
        for k in range(1, 4):
            yy = rect.y + rect.h * k // 4
            pygame.draw.line(surf, (34, 40, 50), (rect.x + 6, yy), (rect.right - 6, yy))
        h = sim.history
        if len(h) < 2:
            return
        t_max = max(h[-1][0], 200)
        n = len(sim.survivors) or 1
        inner = rect.inflate(-12, -12)

        def pts(idx, scale):
            return [(inner.x + t / t_max * inner.w, inner.bottom - v / scale * inner.h) for t, *vals in h
                    for v in [vals[idx - 1]]]

        cov = pts(1, 100)
        area = pygame.Surface(rect.size, pygame.SRCALPHA)
        poly = [(p[0] - rect.x, p[1] - rect.y) for p in cov]
        pygame.draw.polygon(area, (63, 208, 255, 45), [(poly[0][0], inner.bottom - rect.y)] + poly + [(poly[-1][0], inner.bottom - rect.y)])
        surf.blit(area, rect.topleft)
        for idx, scale, col in ((1, 100, ACCENT), (2, n, OK), (3, n, (229, 231, 235)), (4, n, BAD)):
            pygame.draw.lines(surf, col, False, pts(idx, scale), 2)
