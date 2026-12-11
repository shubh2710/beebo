"""Interactive HUD tab panels: Top Nav + Animated Brain Icon, Hardware, Memory, Settings."""

from __future__ import annotations

import math
import time
from typing import Any

import pygame

from body.state.store import DashboardSnapshot

BG_DARK = (4, 8, 14)
CARD_BG = (8, 16, 26)
CARD_BORDER = (18, 125, 155)
CYAN = (0, 230, 255)
CYAN_DIM = (22, 95, 118)
CYAN_SOFT = (120, 240, 255)
AMBER = (255, 184, 32)
GREEN = (45, 225, 130)
RED = (255, 72, 88)
PURPLE = (178, 120, 255)
TEXT_PRIMARY = (232, 246, 255)
TEXT_MUTED = (130, 165, 185)

TABS = ("OVERVIEW", "HARDWARE", "MEMORY", "SETTINGS")


def draw_button(
    surface: pygame.Surface,
    rect: pygame.Rect,
    label: str,
    font: pygame.font.Font,
    *,
    border: tuple[int, int, int] = CYAN_DIM,
    text_color: tuple[int, int, int] = TEXT_PRIMARY,
    fill: tuple[int, int, int] = (12, 26, 38),
) -> pygame.Rect:
    pygame.draw.rect(surface, fill, rect, border_radius=5)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=5)
    surf = font.render(label, True, text_color)
    surface.blit(surf, surf.get_rect(center=rect.center))
    return rect


def draw_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    title: str,
    fcache: Any,
    accent: tuple[int, int, int] = CYAN,
) -> pygame.Rect:
    pygame.draw.rect(surface, CARD_BG, rect, border_radius=6)
    pygame.draw.rect(surface, CARD_BORDER, rect, width=1, border_radius=6)
    cl = 10
    for (x, y), (dx, dy) in (
        ((rect.left, rect.top), (cl, cl)),
        ((rect.right - 1, rect.top), (-cl, cl)),
        ((rect.left, rect.bottom - 1), (cl, -cl)),
        ((rect.right - 1, rect.bottom - 1), (-cl, -cl)),
    ):
        pygame.draw.line(surface, accent, (x, y), (x + dx, y), 2)
        pygame.draw.line(surface, accent, (x, y), (x, y + dy), 2)
    tfont = fcache.get(11, bold=True)
    tsurf = tfont.render(title, True, accent)
    surface.blit(tsurf, (rect.left + 10, rect.top + 6))
    pygame.draw.line(
        surface, CYAN_DIM, (rect.left + 8, rect.top + 24), (rect.right - 8, rect.top + 24), 1
    )
    return pygame.Rect(rect.left + 10, rect.top + 30, rect.width - 20, max(10, rect.height - 38))


def draw_top_nav_bar(
    surface: pygame.Surface,
    rect: pygame.Rect,
    active_tab: str,
    snapshot: DashboardSnapshot,
    fcache: Any,
    elapsed_s: float,
) -> dict[str, pygame.Rect]:
    """Draw tab pills, animated Brain Memory icon, and +FILE upload button."""

    hitboxes: dict[str, pygame.Rect] = {}
    font = fcache.get(11, bold=True)
    x = rect.left
    for tab in TABS:
        w = max(72, font.size(tab)[0] + 18)
        btn = pygame.Rect(x, rect.top, w, rect.height)
        selected = tab == active_tab
        draw_button(
            surface,
            btn,
            tab,
            font,
            border=CYAN if selected else CYAN_DIM,
            text_color=CYAN if selected else TEXT_MUTED,
            fill=(16, 40, 56) if selected else (10, 20, 30),
        )
        hitboxes[f"tab:{tab}"] = btn
        x += w + 6

    # Upload File button (right-aligned)
    file_count = len(snapshot.session_files)
    file_lbl = f"+ FILE ({file_count})" if file_count else "+ FILE"
    fw = max(68, font.size(file_lbl)[0] + 16)
    file_rect = pygame.Rect(rect.right - fw, rect.top, fw, rect.height)
    draw_button(
        surface,
        file_rect,
        file_lbl,
        font,
        border=AMBER if file_count else CYAN_DIM,
        text_color=AMBER if file_count else TEXT_PRIMARY,
    )
    hitboxes["action:upload_file"] = file_rect

    # Animated Brain Memory Icon pill (just left of +FILE)
    mem = snapshot.memory
    pulsing = time.monotonic() < mem.pulse_until
    mem_lbl = f"MEM {mem.count}"
    mw = max(84, font.size(mem_lbl)[0] + 34)
    mem_rect = pygame.Rect(file_rect.left - mw - 8, rect.top, mw, rect.height)

    if pulsing:
        pulse = 0.5 + 0.5 * math.sin(elapsed_s * 12.0)
        glow_rect = mem_rect.inflate(int(6 + pulse * 6), int(4 + pulse * 4))
        pygame.draw.rect(surface, PURPLE, glow_rect, width=2, border_radius=8)
        fill = (42, 24, 68)
        border = PURPLE
        tcol = (240, 220, 255)
    else:
        fill = (16, 22, 42)
        border = PURPLE if mem.count > 0 else CYAN_DIM
        tcol = PURPLE if mem.count > 0 else TEXT_MUTED

    pygame.draw.rect(surface, fill, mem_rect, border_radius=6)
    pygame.draw.rect(surface, border, mem_rect, width=1, border_radius=6)

    # Stylized brain icon (two hemispheres + neural pulse dot)
    bx, by = mem_rect.left + 14, mem_rect.centery
    pygame.draw.circle(surface, border, (bx - 3, by - 2), 5, width=1)
    pygame.draw.circle(surface, border, (bx + 3, by - 2), 5, width=1)
    pygame.draw.circle(surface, border, (bx - 2, by + 3), 4, width=1)
    pygame.draw.circle(surface, border, (bx + 2, by + 3), 4, width=1)
    if pulsing:
        pygame.draw.circle(surface, GREEN, (bx, by), 3)
    lbl_surf = font.render(mem_lbl, True, tcol)
    surface.blit(lbl_surf, (mem_rect.left + 26, mem_rect.centery - lbl_surf.get_height() // 2))
    hitboxes["tab:MEMORY"] = mem_rect

    return hitboxes


def draw_hardware_tab(
    surface: pygame.Surface,
    rect: pygame.Rect,
    snapshot: DashboardSnapshot,
    fcache: Any,
) -> dict[str, pygame.Rect]:
    """Draw 2WD motors, ultrasonic radar, 2-axis FPV servos, LDR, and GC9A01 TFT cards."""

    hitboxes: dict[str, pygame.Rect] = {}
    gap = 8
    top_h = round(rect.height * 0.52)
    bot_h = rect.height - top_h - gap
    half_w = (rect.width - gap) // 2

    motor_rect = pygame.Rect(rect.left, rect.top, half_w, top_h)
    ultra_rect = pygame.Rect(motor_rect.right + gap, rect.top, rect.width - half_w - gap, top_h)
    cam_rect = pygame.Rect(rect.left, motor_rect.bottom + gap, half_w, bot_h)
    env_rect = pygame.Rect(
        cam_rect.right + gap, motor_rect.bottom + gap, rect.width - half_w - gap, bot_h
    )

    hitboxes.update(_draw_motors_card(surface, motor_rect, snapshot, fcache))
    hitboxes.update(_draw_ultrasonic_card(surface, ultra_rect, snapshot, fcache))
    hitboxes.update(_draw_camera_servos_card(surface, cam_rect, snapshot, fcache))
    hitboxes.update(_draw_ldr_and_tft_card(surface, env_rect, snapshot, fcache))
    return hitboxes


def _draw_motors_card(
    surface: pygame.Surface, rect: pygame.Rect, snapshot: DashboardSnapshot, fcache: Any
) -> dict[str, pygame.Rect]:
    hitboxes: dict[str, pygame.Rect] = {}
    m = snapshot.hardware.motors
    inner = draw_card(surface, rect, "2WD DRIVE SYSTEM (L298N)", fcache, accent=CYAN)
    font = fcache.get(11, bold=True)
    small = fcache.get(11)

    # Connection & ON/OFF toggle
    conn_txt = "CONNECTED" if m.connected else "NOT DETECTED"
    conn_col = GREEN if m.connected else RED
    surface.blit(font.render(conn_txt, True, conn_col), (inner.left, inner.top))
    tog = pygame.Rect(inner.right - 56, inner.top - 2, 54, 18)
    hitboxes["toggle:motors"] = draw_button(
        surface,
        tog,
        "ON" if m.enabled else "OFF",
        font,
        border=GREEN if m.enabled else RED,
        text_color=GREEN if m.enabled else RED,
    )

    # Left & Right motor bars
    y = inner.top + 24
    for label, spd in (("LEFT MOTOR", m.left_speed), ("RIGHT MOTOR", m.right_speed)):
        surface.blit(small.render(f"{label}: {spd:+d}%", True, TEXT_PRIMARY), (inner.left, y))
        bar_bg = pygame.Rect(inner.left + 115, y + 2, max(40, inner.width - 120), 10)
        pygame.draw.rect(surface, (16, 30, 44), bar_bg, border_radius=4)
        fill_w = int(bar_bg.width * min(100, abs(spd)) / 100)
        if fill_w > 0:
            col = GREEN if spd > 0 else AMBER
            pygame.draw.rect(
                surface, col, (bar_bg.left, bar_bg.top, fill_w, bar_bg.height), border_radius=4
            )
        y += 20

    surface.blit(
        small.render(f"STATE: {m.direction.upper()}", True, AMBER if m.moving else TEXT_MUTED),
        (inner.left, y + 2),
    )

    # Clickable D-pad controls
    cy = min(inner.bottom - 52, y + 26)
    cx = inner.centerx
    bw, bh = 58, 22
    hitboxes["move:forward"] = draw_button(
        surface, pygame.Rect(cx - bw // 2, cy, bw, bh), "FWD", font, border=CYAN
    )
    hitboxes["move:left"] = draw_button(
        surface, pygame.Rect(cx - bw - 34, cy + 26, bw, bh), "LEFT", font, border=CYAN
    )
    hitboxes["move:stop"] = draw_button(
        surface,
        pygame.Rect(cx - bw // 2, cy + 26, bw, bh),
        "STOP",
        font,
        border=RED,
        text_color=RED,
    )
    hitboxes["move:right"] = draw_button(
        surface, pygame.Rect(cx + 34, cy + 26, bw, bh), "RIGHT", font, border=CYAN
    )
    hitboxes["move:backward"] = draw_button(
        surface, pygame.Rect(cx - bw // 2, cy + 52, bw, bh), "BACK", font, border=CYAN
    )
    return hitboxes


def _draw_ultrasonic_card(
    surface: pygame.Surface, rect: pygame.Rect, snapshot: DashboardSnapshot, fcache: Any
) -> dict[str, pygame.Rect]:
    hitboxes: dict[str, pygame.Rect] = {}
    u = snapshot.hardware.ultrasonic
    inner = draw_card(surface, rect, "ULTRASONIC SCANNER + SERVO", fcache, accent=AMBER)
    font = fcache.get(11, bold=True)
    small = fcache.get(11)

    conn_col = GREEN if u.connected else RED
    surface.blit(
        font.render("CONNECTED" if u.connected else "NOT DETECTED", True, conn_col),
        (inner.left, inner.top),
    )
    tog = pygame.Rect(inner.right - 56, inner.top - 2, 54, 18)
    hitboxes["toggle:ultrasonic"] = draw_button(
        surface,
        tog,
        "ON" if u.enabled else "OFF",
        font,
        border=GREEN if u.enabled else RED,
        text_color=GREEN if u.enabled else RED,
    )

    # Semicircular 180-deg radar arc
    radius = max(28, min(inner.width // 3, inner.height // 2 - 22))
    cx, cy = inner.centerx, inner.top + 34 + radius
    for frac in (0.5, 1.0):
        r = int(radius * frac)
        pygame.draw.arc(
            surface,
            CYAN_DIM,
            pygame.Rect(cx - r, cy - r, r * 2, r * 2),
            0.0,
            math.pi,
            1,
        )
    pygame.draw.line(surface, CYAN_DIM, (cx - radius, cy), (cx + radius, cy), 1)

    # Servo needle
    rad = math.radians(max(0, min(180, u.servo_angle)))
    nx = cx + int(math.cos(rad) * radius)
    ny = cy - int(math.sin(rad) * radius)
    needle_col = RED if u.obstacle_detected else GREEN
    pygame.draw.line(surface, needle_col, (cx, cy), (nx, ny), 2)
    pygame.draw.circle(surface, needle_col, (nx, ny), 4)

    dist_txt = f"{u.distance_cm:.1f} cm" if u.distance_cm is not None else "-- cm"
    info_y = cy + 8
    surface.blit(
        font.render(f"DIST: {dist_txt}  |  SERVO: {u.servo_angle} deg", True, TEXT_PRIMARY),
        (inner.left, info_y),
    )
    obs_txt = "OBSTACLE ALERT!" if u.obstacle_detected else "PATH CLEAR"
    surface.blit(
        small.render(obs_txt, True, RED if u.obstacle_detected else GREEN),
        (inner.left, info_y + 18),
    )

    scan_btn = pygame.Rect(inner.right - 88, inner.bottom - 24, 84, 22)
    hitboxes["action:scan"] = draw_button(
        surface, scan_btn, "SCAN NOW", font, border=AMBER, text_color=AMBER
    )
    return hitboxes


def _draw_camera_servos_card(
    surface: pygame.Surface, rect: pygame.Rect, snapshot: DashboardSnapshot, fcache: Any
) -> dict[str, pygame.Rect]:
    hitboxes: dict[str, pygame.Rect] = {}
    c = snapshot.hardware.camera_mount
    inner = draw_card(surface, rect, "2-AXIS FPV CAMERA SERVOS", fcache, accent=CYAN)
    font = fcache.get(11, bold=True)
    small = fcache.get(11)

    cam_col = GREEN if c.connected else RED
    surface.blit(
        font.render("CONNECTED" if c.connected else "NOT DETECTED", True, cam_col),
        (inner.left, inner.top),
    )
    tog = pygame.Rect(inner.right - 56, inner.top - 2, 54, 18)
    hitboxes["toggle:camera_mount"] = draw_button(
        surface,
        tog,
        "ON" if c.enabled else "OFF",
        font,
        border=GREEN if c.enabled else RED,
        text_color=GREEN if c.enabled else RED,
    )

    y = inner.top + 26
    angles_txt = f"PAN (H): {c.pan_angle} deg    TILT (V): {c.tilt_angle} deg"
    surface.blit(small.render(angles_txt, True, TEXT_PRIMARY), (inner.left, y))
    y += 24
    bw, bh = 54, 22
    hitboxes["cam:left"] = draw_button(surface, pygame.Rect(inner.left, y, bw, bh), "PAN -", font)
    hitboxes["cam:center"] = draw_button(
        surface, pygame.Rect(inner.left + bw + 6, y, bw + 6, bh), "CENTER", font, border=AMBER
    )
    hitboxes["cam:right"] = draw_button(
        surface, pygame.Rect(inner.left + 2 * bw + 18, y, bw, bh), "PAN +", font
    )
    y += 28
    hitboxes["cam:up"] = draw_button(
        surface, pygame.Rect(inner.left, y, bw + 12, bh), "TILT UP", font
    )
    hitboxes["cam:down"] = draw_button(
        surface, pygame.Rect(inner.left + bw + 20, y, bw + 18, bh), "TILT DN", font
    )
    return hitboxes


def _draw_ldr_and_tft_card(
    surface: pygame.Surface, rect: pygame.Rect, snapshot: DashboardSnapshot, fcache: Any
) -> dict[str, pygame.Rect]:
    hitboxes: dict[str, pygame.Rect] = {}
    ldr = snapshot.hardware.ldr
    tft = snapshot.hardware.tft_display
    inner = draw_card(surface, rect, "LDR LIGHT & GC9A01 ROUND TFT", fcache, accent=CYAN)
    font = fcache.get(11, bold=True)
    small = fcache.get(11)

    # LDR Section
    surface.blit(font.render("5mm LDR AMBIENT LIGHT", True, AMBER), (inner.left, inner.top))
    hitboxes["toggle:ldr"] = draw_button(
        surface,
        pygame.Rect(inner.right - 56, inner.top - 2, 54, 18),
        "ON" if ldr.enabled else "OFF",
        font,
        border=GREEN if ldr.enabled else RED,
        text_color=GREEN if ldr.enabled else RED,
    )
    pct_txt = f"{ldr.light_percent}%" if ldr.light_percent is not None else "--"
    surface.blit(
        small.render(f"LEVEL: {ldr.level_label} ({pct_txt})", True, TEXT_PRIMARY),
        (inner.left, inner.top + 20),
    )
    bar = pygame.Rect(inner.left, inner.top + 38, inner.width - 8, 10)
    pygame.draw.rect(surface, (16, 30, 44), bar, border_radius=4)
    if ldr.light_percent is not None:
        fw = int(bar.width * max(0, min(100, ldr.light_percent)) / 100)
        pygame.draw.rect(surface, AMBER, (bar.left, bar.top, fw, bar.height), border_radius=4)

    # GC9A01 TFT Section
    ty = inner.top + 60
    pygame.draw.line(surface, CYAN_DIM, (inner.left, ty - 6), (inner.right, ty - 6), 1)
    surface.blit(font.render("GC9A01 240x240 IPS TFT", True, CYAN), (inner.left, ty))
    hitboxes["toggle:tft_display"] = draw_button(
        surface,
        pygame.Rect(inner.right - 56, ty - 2, 54, 18),
        "ON" if tft.enabled else "OFF",
        font,
        border=GREEN if tft.enabled else RED,
        text_color=GREEN if tft.enabled else RED,
    )
    tcol = GREEN if (tft.connected and tft.enabled) else (AMBER if tft.connected else RED)
    surface.blit(small.render(f"STATUS: {tft.status}", True, tcol), (inner.left, ty + 20))
    # Tiny round TFT indicator circle
    rc = (inner.right - 26, min(inner.bottom - 16, ty + 28))
    pygame.draw.circle(surface, (14, 24, 34), rc, 13)
    pygame.draw.circle(surface, tcol, rc, 13, width=2)
    return hitboxes


def draw_memory_tab(
    surface: pygame.Surface,
    rect: pygame.Rect,
    snapshot: DashboardSnapshot,
    fcache: Any,
) -> dict[str, pygame.Rect]:
    """Draw persistent AI memory viewer/manager + session-only uploaded files panel."""

    hitboxes: dict[str, pygame.Rect] = {}
    gap = 8
    mem_h = round(rect.height * 0.68)
    file_h = rect.height - mem_h - gap

    mem_rect = pygame.Rect(rect.left, rect.top, rect.width, mem_h)
    file_rect = pygame.Rect(rect.left, mem_rect.bottom + gap, rect.width, file_h)

    inner = draw_card(
        surface,
        mem_rect,
        f"AI LONG-TERM VECTOR MEMORY ({snapshot.memory.count} SAVED)",
        fcache,
        accent=PURPLE,
    )
    font = fcache.get(11, bold=True)
    small = fcache.get(11)

    ref_btn = pygame.Rect(mem_rect.right - 84, mem_rect.top + 4, 74, 18)
    hitboxes["action:refresh_memory"] = draw_button(
        surface, ref_btn, "REFRESH", font, border=PURPLE, text_color=PURPLE
    )

    y = inner.top
    summary = snapshot.memory.summary or "No previous session summary yet."
    hdr = font.render("SESSION SUMMARY (persists across restarts):", True, AMBER)
    surface.blit(hdr, (inner.left, y))
    y += 16
    surface.blit(small.render(summary[:88], True, TEXT_PRIMARY), (inner.left, y))
    y += 22
    pygame.draw.line(surface, CYAN_DIM, (inner.left, y - 4), (inner.right, y - 4), 1)

    if not snapshot.memory.items:
        surface.blit(
            small.render(
                "Say 'Beebo remember ...' to save names, notes, schedules, or preferences.",
                True,
                TEXT_MUTED,
            ),
            (inner.left, y + 6),
        )
    else:
        for item in snapshot.memory.items:
            if y + 22 > inner.bottom:
                break
            cat = f"[{item.category.upper()}]"
            surface.blit(font.render(cat, True, PURPLE), (inner.left, y + 2))
            max_chars = max(20, (inner.width - 150) // 7)
            txt = item.text if len(item.text) <= max_chars else item.text[: max_chars - 3] + "..."
            surface.blit(small.render(txt, True, TEXT_PRIMARY), (inner.left + 88, y + 2))
            del_btn = pygame.Rect(inner.right - 44, y, 42, 18)
            hitboxes[f"del_mem:{item.id}"] = draw_button(
                surface, del_btn, "DEL", font, border=RED, text_color=RED
            )
            y += 23

    # Session Files Card
    finner = draw_card(
        surface,
        file_rect,
        "SESSION FILES (FOR CURRENT TASK ONLY — NOT SAVED TO MEMORY)",
        fcache,
        accent=AMBER,
    )
    up_btn = pygame.Rect(file_rect.right - 96, file_rect.top + 4, 86, 18)
    hitboxes["action:upload_file"] = draw_button(
        surface, up_btn, "UPLOAD FILE", font, border=AMBER, text_color=AMBER
    )

    fy = finner.top
    if not snapshot.session_files:
        empty_msg = "No files uploaded. Click UPLOAD FILE to analyze a document."
        surface.blit(small.render(empty_msg, True, TEXT_MUTED), (finner.left, fy + 4))
    else:
        for f in snapshot.session_files:
            if fy + 22 > finner.bottom:
                break
            kb = max(1, f.size_bytes // 1024)
            label = f"{f.filename}  ({kb} KB, {f.char_count} chars)"
            surface.blit(small.render(label[:72], True, TEXT_PRIMARY), (finner.left, fy + 2))
            rm_btn = pygame.Rect(finner.right - 56, fy, 54, 18)
            hitboxes[f"del_file:{f.file_id}"] = draw_button(
                surface, rm_btn, "REMOVE", font, border=RED, text_color=RED
            )
            fy += 23
    return hitboxes


def draw_settings_tab(
    surface: pygame.Surface,
    rect: pygame.Rect,
    snapshot: DashboardSnapshot,
    fcache: Any,
) -> dict[str, pygame.Rect]:
    """Draw hardware ON/OFF switches with connection validation + system health overview."""

    hitboxes: dict[str, pygame.Rect] = {}
    gap = 8
    top_h = round(rect.height * 0.58)
    bot_h = rect.height - top_h - gap

    hw_rect = pygame.Rect(rect.left, rect.top, rect.width, top_h)
    sys_rect = pygame.Rect(rect.left, hw_rect.bottom + gap, rect.width, bot_h)

    inner = draw_card(
        surface, hw_rect, "HARDWARE MODULES // VALIDATION & ON/OFF SWITCHES", fcache, accent=CYAN
    )
    font = fcache.get(11, bold=True)
    small = fcache.get(11)
    hw = snapshot.hardware

    rows = (
        ("motors", "2WD Drive Motors (L298N H-Bridge)", hw.motors.connected, hw.motors.enabled),
        (
            "ultrasonic",
            "Ultrasonic Sensor (HC-SR04 + Servo)",
            hw.ultrasonic.connected,
            hw.ultrasonic.enabled,
        ),
        ("ldr", "5mm LDR Ambient Light Sensor", hw.ldr.connected, hw.ldr.enabled),
        (
            "camera_mount",
            "2-Axis FPV Camera Mount (2x SG90)",
            hw.camera_mount.connected,
            hw.camera_mount.enabled,
        ),
        (
            "tft_display",
            "GC9A01 240x240 Round IPS TFT",
            hw.tft_display.connected,
            hw.tft_display.enabled,
        ),
    )
    y = inner.top + 4
    for key, title, connected, enabled in rows:
        if y + 26 > inner.bottom:
            break
        surface.blit(small.render(title, True, TEXT_PRIMARY), (inner.left, y + 3))
        badge_txt = "CONNECTED" if connected else "NOT DETECTED"
        badge_col = GREEN if connected else RED
        surface.blit(font.render(badge_txt, True, badge_col), (inner.right - 175, y + 3))
        sw = pygame.Rect(inner.right - 66, y, 62, 22)
        hitboxes[f"toggle:{key}"] = draw_button(
            surface,
            sw,
            "ON" if enabled else "OFF",
            font,
            border=GREEN if enabled else RED,
            text_color=GREEN if enabled else RED,
            fill=(14, 42, 30) if enabled else (42, 16, 20),
        )
        y += 30

    # System Health Card
    sinner = draw_card(surface, sys_rect, "SYSTEM HEALTH & CONNECTIONS", fcache, accent=CYAN)
    sys_m = snapshot.system
    temp_txt = f"{sys_m.cpu_temp_c:.1f} C" if sys_m.cpu_temp_c is not None else "N/A"
    brain_st = "ONLINE" if sys_m.brain_online else "OFFLINE"
    net_st = "UP" if sys_m.network_online else "DOWN"
    cam_st = "OK" if sys_m.camera_ok else "OFF"
    mic_st = "OK" if sys_m.mic_ok else "OFF"
    spk_st = "OK" if sys_m.speaker_ok else "OFF"
    lines = (
        f"CPU: {sys_m.cpu_percent:.0f}%   RAM: {sys_m.ram_percent:.0f}%   "
        f"DISK: {sys_m.disk_percent:.0f}%   TEMP: {temp_txt}",
        f"IP: {sys_m.ip_address}   BRAIN: {brain_st}   NET: {net_st}",
        f"CAMERA: {cam_st}   MIC: {mic_st}   SPEAKER: {spk_st}",
        "SHORTCUTS: [1-4] Tabs  |  [P] Pause Logs  |  [C] Clear Logs  |  [Q/ESC] Quit",
    )
    sy = sinner.top + 2
    for idx, text in enumerate(lines):
        if sy + 18 > sinner.bottom:
            break
        col = TEXT_MUTED if idx == 3 else TEXT_PRIMARY
        surface.blit(small.render(text, True, col), (sinner.left, sy))
        sy += 20
    return hitboxes
