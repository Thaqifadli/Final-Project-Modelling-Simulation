"""
sprites.py - small images drawn in code (no image files needed).
Everything is drawn 4x larger, then smooth-scaled down, which gives soft anti-aliased edges.
"""
import math

import pygame

SS = 4   # supersampling factor


def _down(surf, size):
    return pygame.transform.smoothscale(surf, size)


def drone(color, size, blade_angle=0.0, dead=False):
    """Top-down quadcopter facing north (up)."""
    B = size * SS
    s = pygame.Surface((B, B), pygame.SRCALPHA)
    c = B / 2
    a = B * 0.32
    body_col = (110, 110, 112) if dead else color
    frame = (38, 41, 46)
    rotors = [(c - a, c - a), (c + a, c - a), (c - a, c + a), (c + a, c + a)]
    for x, y in rotors:                                     # spinning disc blur
        pygame.draw.circle(s, (205, 214, 222, 0 if dead else 70), (x, y), B * 0.17)
    pygame.draw.line(s, frame, rotors[0], rotors[3], int(B * 0.065))
    pygame.draw.line(s, frame, rotors[1], rotors[2], int(B * 0.065))
    for x, y in rotors:
        pygame.draw.circle(s, (205, 214, 222, 120), (x, y), B * 0.17, max(1, int(B * 0.01)))
        pygame.draw.circle(s, (26, 28, 32), (x, y), B * 0.045)
        if not dead:
            for k in (0, 1):
                ang = math.radians(blade_angle + k * 180 + (x + y))   # each rotor slightly out of phase
                ex, ey = x + math.cos(ang) * B * 0.15, y + math.sin(ang) * B * 0.15
                pygame.draw.line(s, (22, 24, 27), (x, y), (ex, ey), max(2, int(B * 0.03)))
    w, h = B * 0.30, B * 0.42
    pygame.draw.rect(s, (30, 32, 36), (c - w / 2, c - h / 2, w, h), border_radius=int(B * 0.07))
    w2, h2 = B * 0.21, B * 0.29
    pygame.draw.rect(s, body_col, (c - w2 / 2, c - h2 / 2 + B * 0.01, w2, h2), border_radius=int(B * 0.05))
    pygame.draw.rect(s, tuple(min(255, v + 60) for v in body_col), (c - w2 / 2 + B * 0.02, c - h2 / 2 + B * 0.03, w2 * 0.35, h2 * 0.5),
                     border_radius=int(B * 0.03))                     # glossy highlight
    pygame.draw.circle(s, (12, 14, 18), (c, c - h / 2 + B * 0.015), B * 0.04)   # camera gimbal (front)
    for sx in (-1, 1):
        pygame.draw.circle(s, (255, 255, 255), (c + sx * B * 0.09, c - h / 2 + B * 0.04), B * 0.022)
        pygame.draw.circle(s, (255, 40, 40), (c + sx * B * 0.09, c + h / 2 - B * 0.04), B * 0.022)
    return _down(s, (size, size))


def shadow(surf, alpha=85):
    sh = surf.copy()
    sh.fill((0, 0, 0, alpha), special_flags=pygame.BLEND_RGBA_MULT)
    return sh


def ambulance(cell, phase):
    """Top-down ambulance facing north. phase: 0 = lights off, 1 = red, 2 = blue."""
    L, Wd = int(cell * 2.0), int(cell * 1.05)
    BL, BW = L * SS, Wd * SS
    s = pygame.Surface((BW, BL), pygame.SRCALPHA)
    pygame.draw.rect(s, (244, 244, 242), (0, 0, BW, BL), border_radius=int(BW * 0.18))
    pygame.draw.rect(s, (26, 34, 44), (BW * 0.1, BL * 0.12, BW * 0.8, BL * 0.13), border_radius=int(BW * 0.08))  # windscreen
    pygame.draw.rect(s, (217, 38, 47), (0, BL * 0.3, BW * 0.1, BL * 0.65))                                     # side stripes
    pygame.draw.rect(s, (217, 38, 47), (BW * 0.9, BL * 0.3, BW * 0.1, BL * 0.65))
    cx, cy = BW / 2, BL * 0.66
    pygame.draw.rect(s, (217, 38, 47), (cx - BW * 0.22, cy - BW * 0.07, BW * 0.44, BW * 0.14))                   # roof cross
    pygame.draw.rect(s, (217, 38, 47), (cx - BW * 0.07, cy - BW * 0.22, BW * 0.14, BW * 0.44))
    red = (255, 40, 40) if phase == 1 else (90, 20, 20)
    blue = (60, 110, 255) if phase == 2 else (20, 26, 80)
    pygame.draw.rect(s, red, (BW * 0.12, BL * 0.29, BW * 0.36, BL * 0.06), border_radius=6)
    pygame.draw.rect(s, blue, (BW * 0.52, BL * 0.29, BW * 0.36, BL * 0.06), border_radius=6)
    pygame.draw.rect(s, (200, 200, 198), (0, 0, BW, BL), max(2, int(BW * 0.03)), border_radius=int(BW * 0.18))
    return _down(s, (Wd, L))


PIN_COLORS = {"critical": (229, 38, 63), "stable": (242, 165, 22), "found": (16, 185, 129),
              "rescued": (34, 195, 230), "lost": (107, 114, 128)}


def pin(kind, font, w=22):
    """Map pin with a symbol drawn as shapes (so no special font glyphs are needed)."""
    h = int(w * 1.35)
    BW, BH = w * SS, h * SS
    s = pygame.Surface((BW, BH), pygame.SRCALPHA)
    col = PIN_COLORS[kind]
    r = BW * 0.42
    cx, cy = BW / 2, r + BW * 0.06
    pygame.draw.polygon(s, col, [(cx - r * 0.62, cy + r * 0.6), (cx, BH - 2), (cx + r * 0.62, cy + r * 0.6)])
    pygame.draw.circle(s, col, (cx, cy), r)
    pygame.draw.circle(s, (255, 255, 255), (cx, cy), r, int(BW * 0.06))
    white, lw = (255, 255, 255), int(BW * 0.1)
    if kind == "critical":
        pygame.draw.rect(s, white, (cx - lw / 2, cy - r * 0.55, lw, r * 0.7), border_radius=lw // 2)
        pygame.draw.circle(s, white, (cx, cy + r * 0.42), lw * 0.6)
    elif kind == "stable":
        img = font.render("?", True, white)
        img = pygame.transform.smoothscale(img, (int(r * 1.0), int(r * 1.4)))
        s.blit(img, img.get_rect(center=(cx, cy + r * 0.05)))
    elif kind == "found":
        pygame.draw.lines(s, white, False, [(cx - r * 0.45, cy), (cx - r * 0.1, cy + r * 0.38), (cx + r * 0.5, cy - r * 0.35)], lw)
    elif kind == "rescued":
        pygame.draw.rect(s, white, (cx - r * 0.5, cy - lw / 2, r, lw))
        pygame.draw.rect(s, white, (cx - lw / 2, cy - r * 0.5, lw, r))
    else:
        pygame.draw.line(s, white, (cx - r * 0.4, cy - r * 0.4), (cx + r * 0.4, cy + r * 0.4), lw)
        pygame.draw.line(s, white, (cx + r * 0.4, cy - r * 0.4), (cx - r * 0.4, cy + r * 0.4), lw)
    return _down(s, (w, h))


def glow(radius, color, strength=1.0):
    """Additive light blob: use with special_flags=pygame.BLEND_ADD."""
    d = int(radius * 2)
    s = pygame.Surface((d, d))
    s.fill((0, 0, 0))
    steps = 16
    for i in range(steps):
        t = (i + 1) / steps
        rr = radius * (1 - i / steps)
        k = strength * t * t
        pygame.draw.circle(s, tuple(int(min(255, v * k)) for v in color), (radius, radius), rr)
    return s


def puff(radius, color=(70, 66, 62)):
    """Soft smoke puff with per-pixel alpha."""
    d = int(radius * 2)
    s = pygame.Surface((d, d), pygame.SRCALPHA)
    steps = 12
    for i in range(steps):
        rr = radius * (1 - i / steps)
        pygame.draw.circle(s, (*color, int(22 + i * 9)), (radius, radius), rr)
    return s


def badge(text, color, font):
    img = font.render(text, True, (255, 255, 255))
    d = max(img.get_width(), img.get_height()) + 8
    s = pygame.Surface((d * SS, d * SS), pygame.SRCALPHA)
    pygame.draw.circle(s, (10, 14, 20, 210), (d * SS / 2, d * SS / 2), d * SS / 2)
    pygame.draw.circle(s, color, (d * SS / 2, d * SS / 2), d * SS / 2, SS * 2)
    s = _down(s, (d, d))
    s.blit(img, img.get_rect(center=(d / 2, d / 2)))
    return s
