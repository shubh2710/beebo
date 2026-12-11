"""Futuristic Two-Panel AI Robot Interface & Real-Time HUD Dashboard (Pygame).

Left Panel:  Animated pill-shaped robot pet face with antennae, expressive glowing visor,
             real-time lip-sync mouth, state badge, and live audio waveform visualizer.
Right Panel: Sci-Fi cyan/amber HUD monitoring dashboard with circular radial system gauges,
             voice transcription & LLM response, live camera thumbnail, real sensors, and
             interactive color-coded agent activity logs.

Only the main thread touches Pygame. All data comes from an immutable `DashboardSnapshot`.
"""

from __future__ import annotations

import io
import math
import os
import time
from typing import TYPE_CHECKING

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

from body.eyes.animator import EyeFrame  # noqa: E402
from body.state.store import (  # noqa: E402
    DashboardSnapshot,
    InteractionState,
    LogStatus,
    RobotStateStore,
)
from body.ui.panels import (  # noqa: E402
    TABS,
    draw_hardware_tab,
    draw_memory_tab,
    draw_settings_tab,
    draw_top_nav_bar,
)
from shared.schemas.reaction import Expression  # noqa: E402

if TYPE_CHECKING:
    from body.ui.controller import DashboardController

# Sci-Fi HUD color palette (inspired by the two supplied reference images).
BG_DARK = (4, 8, 14)
CARD_BG = (8, 16, 26)
CARD_BORDER = (18, 125, 155)
CYAN = (0, 230, 255)
CYAN_DIM = (22, 95, 118)
CYAN_SOFT = (120, 240, 255)
AMBER = (255, 184, 32)
GREEN = (45, 225, 130)
RED = (255, 72, 88)
BLUE = (72, 168, 255)
TEXT_PRIMARY = (232, 246, 255)
TEXT_MUTED = (130, 165, 185)

# Robot head shell colors (reference image 1).
HEAD_SHELL = (232, 238, 244)
HEAD_SHADE = (185, 198, 210)
HEAD_OUTLINE = (70, 88, 104)
VISOR_BG = (22, 28, 36)
VISOR_BORDER = (52, 66, 80)

_STATE_COLORS: dict[InteractionState, tuple[int, int, int]] = {
    InteractionState.IDLE: CYAN,
    InteractionState.LISTENING: GREEN,
    InteractionState.TRANSCRIBING: AMBER,
    InteractionState.PROCESSING: AMBER,
    InteractionState.GENERATING: AMBER,
    InteractionState.TTS_GENERATING: AMBER,
    InteractionState.SPEAKING: CYAN_SOFT,
    InteractionState.CAPTURING_IMAGE: AMBER,
    InteractionState.ANALYZING_IMAGE: AMBER,
    InteractionState.READING_SENSORS: BLUE,
    InteractionState.EXECUTING_AGENT: AMBER,
    InteractionState.COMPLETED: GREEN,
    InteractionState.ERROR: RED,
}

_LOG_COLORS: dict[LogStatus, tuple[int, int, int]] = {
    LogStatus.INFO: BLUE,
    LogStatus.WORKING: AMBER,
    LogStatus.SUCCESS: GREEN,
    LogStatus.ERROR: RED,
}


class _FontCache:
    """Caches Pygame fonts lazily so 30 FPS drawing allocates almost nothing."""

    def __init__(self) -> None:
        pygame.font.init()
        self._cache: dict[tuple[int, bool], pygame.font.Font] = {}

    def get(self, size: int, bold: bool = False) -> pygame.font.Font:
        key = (max(10, size), bold)
        font = self._cache.get(key)
        if font is None:
            font = pygame.font.SysFont("consolas,dejavusansmono,monospace", key[0], bold=bold)
            self._cache[key] = font
        return font


class _ThumbnailCache:
    """Decodes the latest camera JPEG once per unique frame."""

    def __init__(self) -> None:
        self._last_bytes: bytes | None = None
        self._surface: pygame.Surface | None = None

    def get(self, jpeg: bytes | None) -> pygame.Surface | None:
        if jpeg is None:
            return None
        if jpeg is self._last_bytes and self._surface is not None:
            return self._surface
        try:
            self._surface = pygame.image.load(io.BytesIO(jpeg), "frame.jpg")
            self._last_bytes = jpeg
        except Exception:
            return self._surface
        return self._surface


def draw_dashboard(
    surface: pygame.Surface,
    frame: EyeFrame,
    snapshot: DashboardSnapshot,
    *,
    fonts: _FontCache | None = None,
    thumbs: _ThumbnailCache | None = None,
    log_scroll: int = 0,
    pause_btn: pygame.Rect | None = None,
    clear_btn: pygame.Rect | None = None,
    active_tab: str = "OVERVIEW",
    hitboxes: dict[str, pygame.Rect] | None = None,
) -> tuple[pygame.Rect, pygame.Rect]:
    """Render the complete two-panel futuristic robot interface onto `surface`."""

    fcache = fonts or _FontCache()
    tcache = thumbs or _ThumbnailCache()
    surface.fill(BG_DARK)
    w, h = surface.get_size()
    pad = max(8, round(min(w, h) * 0.016))

    left_w = round(w * 0.37)
    left_rect = pygame.Rect(pad, pad, left_w - pad, h - pad * 2)
    right_rect = pygame.Rect(left_rect.right + pad, pad, w - left_rect.right - pad * 2, h - pad * 2)

    _draw_left_panel(surface, left_rect, frame, snapshot, fcache)

    nav_h = 26
    nav_rect = pygame.Rect(right_rect.left, right_rect.top, right_rect.width, nav_h)
    body_rect = pygame.Rect(
        right_rect.left,
        nav_rect.bottom + 6,
        right_rect.width,
        max(60, right_rect.height - nav_h - 6),
    )

    nav_hits = draw_top_nav_bar(surface, nav_rect, active_tab, snapshot, fcache, frame.elapsed_s)
    tab_hits: dict[str, pygame.Rect] = {}
    p_btn = pygame.Rect(0, 0, 1, 1)
    c_btn = pygame.Rect(0, 0, 1, 1)

    if active_tab == "HARDWARE":
        tab_hits = draw_hardware_tab(surface, body_rect, snapshot, fcache)
    elif active_tab == "MEMORY":
        tab_hits = draw_memory_tab(surface, body_rect, snapshot, fcache)
    elif active_tab == "SETTINGS":
        tab_hits = draw_settings_tab(surface, body_rect, snapshot, fcache)
    else:
        p_btn, c_btn = _draw_right_panel(
            surface, body_rect, snapshot, fcache, tcache, log_scroll, pause_btn, clear_btn
        )

    if hitboxes is not None:
        hitboxes.clear()
        hitboxes.update(nav_hits)
        hitboxes.update(tab_hits)

    return p_btn, c_btn


def _draw_hud_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    title: str,
    fcache: _FontCache,
    accent: tuple[int, int, int] = CYAN,
) -> pygame.Rect:
    """Draw a sci-fi dark card with glowing corner brackets and return its inner content rect."""

    pygame.draw.rect(surface, CARD_BG, rect, border_radius=8)
    pygame.draw.rect(surface, CARD_BORDER, rect, width=1, border_radius=8)

    # Glowing corner brackets (reference image 2 aesthetic).
    c = 12
    x0, y0, x1, y1 = rect.left, rect.top, rect.right - 1, rect.bottom - 1
    for pts in (
        [(x0, y0 + c), (x0, y0), (x0 + c, y0)],
        [(x1 - c, y0), (x1, y0), (x1, y0 + c)],
        [(x0, y1 - c), (x0, y1), (x0 + c, y1)],
        [(x1 - c, y1), (x1, y1), (x1, y1 - c)],
    ):
        pygame.draw.lines(surface, accent, False, pts, 2)

    header_h = 24
    title_surf = fcache.get(12, bold=True).render(title, True, accent)
    surface.blit(title_surf, (rect.left + 12, rect.top + 6))
    pygame.draw.line(
        surface,
        CYAN_DIM,
        (rect.left + 10, rect.top + header_h),
        (rect.right - 10, rect.top + header_h),
        1,
    )
    return pygame.Rect(
        rect.left + 10,
        rect.top + header_h + 6,
        max(10, rect.width - 20),
        max(10, rect.height - header_h - 14),
    )


def _draw_left_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    frame: EyeFrame,
    snapshot: DashboardSnapshot,
    fcache: _FontCache,
) -> None:
    state_color = _STATE_COLORS.get(snapshot.state, CYAN)
    inner = _draw_hud_card(surface, rect, "BEEBO // AI ROBOT FACE", fcache, accent=state_color)

    # Top ~58%: animated robot head & face; middle ~15%: state pill; bottom ~27%: audio visualizer.
    face_h = round(inner.height * 0.56)
    status_h = round(inner.height * 0.14)
    vis_h = max(40, inner.height - face_h - status_h - 12)

    face_rect = pygame.Rect(inner.left, inner.top, inner.width, face_h)
    status_rect = pygame.Rect(inner.left, face_rect.bottom + 6, inner.width, status_h)
    vis_rect = pygame.Rect(inner.left, status_rect.bottom + 6, inner.width, vis_h)

    _draw_robot_head(surface, face_rect, frame, snapshot, state_color)
    _draw_state_banner(surface, status_rect, snapshot, state_color, fcache)
    _draw_audio_visualizer(surface, vis_rect, snapshot, frame.elapsed_s, state_color, fcache)


def _draw_robot_head(
    surface: pygame.Surface,
    area: pygame.Rect,
    frame: EyeFrame,
    snapshot: DashboardSnapshot,
    state_color: tuple[int, int, int],
) -> None:
    """Cute white pill-shaped robot head with two ball antennae & glowing visor (ref image 1)."""

    t = frame.elapsed_s
    bob = round(math.sin(t * 2.2) * 4)
    cx = area.centerx
    cy = area.centery + round(area.height * 0.06) + bob

    head_w = min(round(area.width * 0.84), round(area.height * 1.08))
    head_h = round(head_w * 0.68)
    head_rect = pygame.Rect(0, 0, head_w, head_h)
    head_rect.center = (cx, cy)

    # Subtle glowing ambient aura ring behind the head.
    aura_r = round(max(head_w, head_h) * 0.54 + 4 * math.sin(t * 3.0))
    pygame.draw.circle(surface, (10, 42, 58), (cx, cy), aura_r, width=2)

    # Two cute ball-tipped antennae on top left & top right.
    ant_len = round(head_h * 0.24)
    wiggle_amp = 6 if snapshot.state is InteractionState.LISTENING else 2
    ant_wiggle = round(math.sin(t * 4.0) * wiggle_amp)
    for side in (-1, 1):
        bx = cx + round(side * head_w * 0.26)
        by = head_rect.top + round(head_h * 0.08)
        tx = bx + side * (round(head_w * 0.05) + ant_wiggle)
        ty = by - ant_len
        pygame.draw.line(surface, HEAD_OUTLINE, (bx, by), (tx, ty), 5)
        pygame.draw.line(surface, HEAD_SHELL, (bx, by), (tx, ty), 3)
        ball_r = max(6, round(head_w * 0.042))
        pygame.draw.circle(surface, HEAD_SHELL, (tx, ty), ball_r)
        pygame.draw.circle(surface, state_color, (tx, ty), max(3, ball_r - 3))
        pygame.draw.circle(surface, HEAD_OUTLINE, (tx, ty), ball_r, width=2)

    # Floating state symbol above head (matching ref image 1: ?, !, ..., Zzz, camera ring).
    sym_y = head_rect.top - round(head_h * 0.18)
    _draw_head_symbol(surface, cx, sym_y, frame, snapshot, state_color)

    # Pill-shaped robot head shell with subtle lower shading.
    rad = round(head_h * 0.45)
    pygame.draw.rect(surface, HEAD_SHADE, head_rect.move(0, 4), border_radius=rad)
    pygame.draw.rect(surface, HEAD_SHELL, head_rect, border_radius=rad)
    pygame.draw.rect(surface, HEAD_OUTLINE, head_rect, width=3, border_radius=rad)

    # Inner dark curved visor screen.
    visor_w = round(head_w * 0.72)
    visor_h = round(head_h * 0.62)
    visor = pygame.Rect(0, 0, visor_w, visor_h)
    visor.center = (cx, cy + round(head_h * 0.02))
    vrad = round(visor_h * 0.36)
    pygame.draw.rect(surface, VISOR_BG, visor, border_radius=vrad)
    pygame.draw.rect(surface, VISOR_BORDER, visor, width=2, border_radius=vrad)

    # Draw glowing cyan face inside the visor based on actual interaction state + expression.
    _draw_visor_face(surface, visor, frame, snapshot, state_color)


def _draw_head_symbol(
    surface: pygame.Surface,
    cx: int,
    cy: int,
    frame: EyeFrame,
    snapshot: DashboardSnapshot,
    color: tuple[int, int, int],
) -> None:
    st = snapshot.state
    if st in (
        InteractionState.PROCESSING,
        InteractionState.GENERATING,
        InteractionState.EXECUTING_AGENT,
        InteractionState.TRANSCRIBING,
    ):
        # Rotating thinking ring + "?" cue.
        angle = frame.elapsed_s * 4.5
        r = 12
        rect = pygame.Rect(cx - r, cy - r, r * 2, r * 2)
        pygame.draw.arc(surface, AMBER, rect, angle, angle + math.pi * 1.3, 3)
    elif st is InteractionState.SPEAKING:
        # Floating cyan speech bubble "..." (reference image 1).
        bub = pygame.Rect(cx - 22, cy - 11, 44, 22)
        pygame.draw.rect(surface, CYAN, bub, border_radius=6)
        for dx in (-10, 0, 10):
            pygame.draw.circle(surface, VISOR_BG, (cx + dx, cy), 3)
    elif st in (InteractionState.CAPTURING_IMAGE, InteractionState.ANALYZING_IMAGE):
        # Camera shutter ring.
        cam_box = pygame.Rect(cx - 16, cy - 10, 32, 20)
        pygame.draw.rect(surface, AMBER, cam_box, width=2, border_radius=4)
        pygame.draw.circle(surface, AMBER, (cx, cy), 5, width=2)
    elif st is InteractionState.ERROR:
        # Warning "!".
        pygame.draw.line(surface, RED, (cx, cy - 11), (cx, cy + 2), 4)
        pygame.draw.circle(surface, RED, (cx, cy + 9), 3)
    elif frame.expression is Expression.SLEEPY:
        # Floating "z Z" (reference image 1).
        drift = (frame.elapsed_s * 0.6) % 1.0
        for i, sz in enumerate((8, 12)):
            zx = cx + 10 + i * 14
            zy = round(cy + 6 - i * 8 - drift * 8)
            pts = [(zx, zy), (zx + sz, zy), (zx, zy + sz), (zx + sz, zy + sz)]
            pygame.draw.lines(surface, CYAN_SOFT, False, pts, 2)
    elif frame.expression is Expression.SURPRISED:
        pygame.draw.line(surface, CYAN, (cx, cy - 11), (cx, cy + 2), 4)
        pygame.draw.circle(surface, CYAN, (cx, cy + 9), 3)


def _draw_visor_face(
    surface: pygame.Surface,
    visor: pygame.Rect,
    frame: EyeFrame,
    snapshot: DashboardSnapshot,
    state_color: tuple[int, int, int],
) -> None:
    st = snapshot.state
    expr = frame.expression
    gx = round(frame.gaze_x * visor.width * 0.06)
    gy = round(frame.gaze_y * visor.height * 0.06)
    eye_y = visor.centery - round(visor.height * 0.08) + gy
    left_x = visor.left + round(visor.width * 0.28) + gx
    right_x = visor.right - round(visor.width * 0.28) + gx
    eye_r = max(10, round(visor.height * 0.19))

    # Eyes
    if st is InteractionState.ERROR:
        for ex in (left_x, right_x):
            s = round(eye_r * 0.75)
            pygame.draw.line(surface, RED, (ex - s, eye_y - s), (ex + s, eye_y + s), 4)
            pygame.draw.line(surface, RED, (ex + s, eye_y - s), (ex - s, eye_y + s), 4)
    elif expr is Expression.SLEEPY and st is InteractionState.IDLE:
        for ex in (left_x, right_x):
            arc = pygame.Rect(ex - eye_r, eye_y - eye_r // 2, eye_r * 2, eye_r)
            pygame.draw.arc(surface, CYAN, arc, math.pi, 2 * math.pi, 4)
    elif expr is Expression.HAPPY and st in (InteractionState.IDLE, InteractionState.COMPLETED):
        for ex in (left_x, right_x):
            arc = pygame.Rect(ex - eye_r, eye_y - eye_r // 2, eye_r * 2, eye_r)
            pygame.draw.arc(surface, CYAN, arc, 0, math.pi, 4)
    else:
        for ex, shape in ((left_x, frame.left), (right_x, frame.right)):
            eh = max(3, round(eye_r * 2 * shape.openness))
            ew = round(eye_r * 2 * shape.width)
            erect = pygame.Rect(0, 0, ew, eh)
            erect.center = (ex, eye_y)
            pygame.draw.ellipse(surface, CYAN, erect)
            if eh >= eye_r:
                # Cute kawaii glints (reference image 1).
                g1 = max(2, eye_r // 3)
                glint_pos = (ex + eye_r // 3, eye_y - eye_r // 4)
                pygame.draw.circle(surface, (235, 252, 255), glint_pos, g1)
                pygame.draw.circle(
                    surface, (235, 252, 255), (ex - eye_r // 3, eye_y + eye_r // 3), max(1, g1 // 2)
                )

    # Camera capture flash ring inside visor.
    if time.monotonic() < snapshot.camera.flash_until:
        pygame.draw.rect(surface, AMBER, visor.inflate(-6, -6), width=3, border_radius=18)

    # Mouth (synchronized with actual audio amplitude during SPEAKING!)
    mx = visor.centerx
    my = visor.bottom - round(visor.height * 0.24)
    if st is InteractionState.SPEAKING:
        amp = max(0.18, snapshot.voice.audio_level)
        mw = round(visor.width * (0.16 + 0.08 * amp))
        mh = max(6, round(visor.height * (0.08 + 0.20 * amp)))
        mrect = pygame.Rect(0, 0, mw, mh)
        mrect.center = (mx, my)
        pygame.draw.ellipse(surface, CYAN, mrect)
        inner = mrect.inflate(-6, -6)
        if inner.width > 4 and inner.height > 4:
            pygame.draw.ellipse(surface, (255, 115, 160), inner)
    elif st is InteractionState.ERROR:
        pygame.draw.line(surface, RED, (mx - 14, my), (mx + 14, my), 4)
    elif st in (
        InteractionState.PROCESSING,
        InteractionState.GENERATING,
        InteractionState.EXECUTING_AGENT,
    ):
        pygame.draw.line(surface, AMBER, (mx - 12, my), (mx + 12, my), 3)
    elif expr is Expression.SURPRISED or st is InteractionState.CAPTURING_IMAGE:
        pygame.draw.circle(surface, CYAN, (mx, my), max(5, round(visor.height * 0.09)), width=3)
    elif expr is Expression.SAD:
        arc = pygame.Rect(mx - 16, my - 4, 32, 18)
        pygame.draw.arc(surface, CYAN, arc, 0, math.pi, 3)
    elif expr is Expression.HAPPY or st is InteractionState.COMPLETED:
        mrect = pygame.Rect(mx - 18, my - 9, 36, 20)
        pygame.draw.arc(surface, CYAN, mrect, math.pi, 2 * math.pi, 4)
        pygame.draw.line(surface, CYAN, (mrect.left, my + 1), (mrect.right, my + 1), 3)
    else:
        arc = pygame.Rect(mx - 14, my - 8, 28, 16)
        pygame.draw.arc(surface, CYAN, arc, math.pi, 2 * math.pi, 3)


def _draw_state_banner(
    surface: pygame.Surface,
    rect: pygame.Rect,
    snapshot: DashboardSnapshot,
    color: tuple[int, int, int],
    fcache: _FontCache,
) -> None:
    pygame.draw.rect(surface, (10, 22, 34), rect, border_radius=6)
    pygame.draw.rect(surface, color, rect, width=1, border_radius=6)

    pygame.draw.circle(surface, color, (rect.left + 16, rect.centery), 6)
    elapsed = max(0.0, time.monotonic() - snapshot.state_started_at)
    state_txt = fcache.get(14, bold=True).render(
        f"STATE: {snapshot.state.value}  ({elapsed:.1f}s)", True, color
    )
    surface.blit(state_txt, (rect.left + 30, rect.top + 6))

    desc = _ellipsize(snapshot.activity_description, max(20, (rect.width - 36) // 7))
    desc_surf = fcache.get(12).render(desc, True, TEXT_PRIMARY)
    surface.blit(desc_surf, (rect.left + 30, rect.top + 26))


def _draw_audio_visualizer(
    surface: pygame.Surface,
    rect: pygame.Rect,
    snapshot: DashboardSnapshot,
    elapsed_s: float,
    color: tuple[int, int, int],
    fcache: _FontCache,
) -> None:
    pygame.draw.rect(surface, (6, 14, 22), rect, border_radius=6)
    pygame.draw.rect(surface, CYAN_DIM, rect, width=1, border_radius=6)

    lbl = fcache.get(11, bold=True).render(
        f"VOICE ACTIVITY // {snapshot.voice.tts_status.upper()}", True, TEXT_MUTED
    )
    surface.blit(lbl, (rect.left + 8, rect.top + 4))

    plot = pygame.Rect(rect.left + 8, rect.top + 22, rect.width - 16, max(16, rect.height - 28))
    mid_y = plot.centery
    pygame.draw.line(surface, (16, 48, 64), (plot.left, mid_y), (plot.right, mid_y), 1)

    wave = snapshot.voice.waveform
    n = len(wave) or 32
    bar_w = max(2, plot.width // n - 2)
    step = plot.width / max(1, n)
    st = snapshot.state

    for i in range(n):
        if st in (
            InteractionState.PROCESSING,
            InteractionState.GENERATING,
            InteractionState.TTS_GENERATING,
        ):
            # Animated cyan processing sweep.
            amp = 0.15 + 0.55 * abs(math.sin(elapsed_s * 5.0 - i * 0.25))
            bar_color = AMBER
        elif st in (InteractionState.LISTENING, InteractionState.SPEAKING):
            amp = wave[i] if i < len(wave) else 0.0
            bar_color = GREEN if st is InteractionState.LISTENING else CYAN
        else:
            amp = max(0.05, (wave[i] if i < len(wave) else 0.0) * 0.4)
            bar_color = CYAN_DIM

        bh = max(3, round(amp * plot.height * 0.88))
        bx = round(plot.left + i * step)
        pygame.draw.rect(
            surface, bar_color, pygame.Rect(bx, mid_y - bh // 2, bar_w, bh), border_radius=2
        )


def _draw_right_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    snapshot: DashboardSnapshot,
    fcache: _FontCache,
    tcache: _ThumbnailCache,
    log_scroll: int,
    pause_btn: pygame.Rect | None,
    clear_btn: pygame.Rect | None,
) -> tuple[pygame.Rect, pygame.Rect]:
    gap = 8
    top_h = round(rect.height * 0.28)
    mid_h = round(rect.height * 0.36)
    bot_h = max(80, rect.height - top_h - mid_h - gap * 2)

    top_rect = pygame.Rect(rect.left, rect.top, rect.width, top_h)
    mid_y = top_rect.bottom + gap
    mid_left_w = round((rect.width - gap) * 0.52)
    voice_rect = pygame.Rect(rect.left, mid_y, mid_left_w, mid_h)
    cam_rect = pygame.Rect(voice_rect.right + gap, mid_y, rect.width - mid_left_w - gap, mid_h)
    logs_rect = pygame.Rect(rect.left, voice_rect.bottom + gap, rect.width, bot_h)

    _draw_system_card(surface, top_rect, snapshot, fcache)
    _draw_voice_card(surface, voice_rect, snapshot, fcache)
    _draw_camera_sensors_card(surface, cam_rect, snapshot, fcache, tcache)
    return _draw_logs_card(surface, logs_rect, snapshot, fcache, log_scroll)


def _draw_system_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    snapshot: DashboardSnapshot,
    fcache: _FontCache,
) -> None:
    sysm = snapshot.system
    inner = _draw_hud_card(surface, rect, "RASPBERRY PI // SYSTEM TELEMETRY", fcache, accent=CYAN)

    # 3 Circular Radial Gauges on the left (matching reference image 2's 87% / 68% / 70%).
    gauges_w = round(inner.width * 0.56)
    gauge_r = min(round(inner.height * 0.38), round(gauges_w / 6.6))
    gauge_y = inner.centery - 4
    items = (
        ("CPU", sysm.cpu_percent),
        ("RAM", sysm.ram_percent),
        ("DISK", sysm.disk_percent),
    )
    for idx, (label, pct) in enumerate(items):
        gx = inner.left + round(gauges_w * (idx + 0.5) / 3)
        _draw_radial_gauge(surface, (gx, gauge_y), gauge_r, pct, label, fcache)

    # Hardware & network status column on the right.
    info_x = inner.left + gauges_w + 10
    info_y = inner.top + 2
    font = fcache.get(12)
    bold = fcache.get(12, bold=True)

    # Status pills row: BRAIN, CAM, MIC, SPK
    pills = (
        ("BRAIN", sysm.brain_online),
        ("CAM", sysm.camera_ok),
        ("MIC", sysm.mic_ok),
        ("SPK", sysm.speaker_ok),
    )
    px = info_x
    for name, ok in pills:
        col = GREEN if ok else RED
        pygame.draw.circle(surface, col, (px + 5, info_y + 7), 4)
        txt = bold.render(name, True, col)
        surface.blit(txt, (px + 12, info_y))
        px += txt.get_width() + 20

    temp_str = f"{sysm.cpu_temp_c:.1f} C" if sysm.cpu_temp_c is not None else "N/A"
    net_str = f"{sysm.ip_address}" + (f" ({sysm.wifi_ssid})" if sysm.wifi_ssid else "")
    lines = [
        f"TEMP: {temp_str}   UP: {_fmt_uptime(sysm.uptime_s)}",
        f"FREE: {sysm.ram_available_mb} MB RAM | {sysm.disk_free_gb:.1f} GB DISK",
        f"NET : {net_str}",
    ]
    for i, line in enumerate(lines):
        clipped = _ellipsize(line, max(16, (inner.right - info_x) // 7))
        surf = font.render(clipped, True, TEXT_PRIMARY)
        surface.blit(surf, (info_x, info_y + 24 + i * 20))


def _draw_radial_gauge(
    surface: pygame.Surface,
    center: tuple[int, int],
    radius: int,
    percent: float,
    label: str,
    fcache: _FontCache,
) -> None:
    radius = max(18, radius)
    pct = min(100.0, max(0.0, percent))
    color = RED if pct >= 85 else (AMBER if pct >= 65 else CYAN)

    pygame.draw.circle(surface, (16, 42, 56), center, radius, width=5)
    pygame.draw.circle(surface, CYAN_DIM, center, radius + 4, width=1)
    if pct > 0.5:
        rect = pygame.Rect(center[0] - radius, center[1] - radius, radius * 2, radius * 2)
        start = math.pi / 2
        span = (pct / 100.0) * 2 * math.pi
        pygame.draw.arc(surface, color, rect, start - span, start, 5)

    val_surf = fcache.get(max(12, radius // 2), bold=True).render(f"{pct:.0f}%", True, AMBER)
    surface.blit(val_surf, val_surf.get_rect(center=center))
    lbl_surf = fcache.get(11, bold=True).render(label, True, TEXT_MUTED)
    surface.blit(lbl_surf, lbl_surf.get_rect(midtop=(center[0], center[1] + radius + 5)))


def _draw_voice_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    snapshot: DashboardSnapshot,
    fcache: _FontCache,
) -> None:
    inner = _draw_hud_card(surface, rect, "VOICE INTERACTION // PIPELINE", fcache, accent=CYAN)
    v = snapshot.voice
    bold = fcache.get(12, bold=True)
    body = fcache.get(12)
    max_chars = max(20, inner.width // 7)

    # Listening / User speech
    y = inner.top
    surface.blit(bold.render(f"USER [{v.transcript_status}]", True, GREEN), (inner.left, y))
    y += 18
    user_text = v.transcript or "Waiting for speech..."
    for line in _wrap(user_text, max_chars)[:3]:
        surface.blit(body.render(line, True, TEXT_PRIMARY), (inner.left + 4, y))
        y += 16

    y = max(y + 6, inner.centery)
    pygame.draw.line(surface, CYAN_DIM, (inner.left, y - 4), (inner.right, y - 4), 1)
    surface.blit(bold.render(f"BEEBO [{v.response_status}]", True, AMBER), (inner.left, y))
    y += 18
    reply_text = v.response_text or "No response yet."
    for line in _wrap(reply_text, max_chars)[:4]:
        if y + 14 <= inner.bottom:
            surface.blit(body.render(line, True, CYAN_SOFT), (inner.left + 4, y))
            y += 16


def _draw_camera_sensors_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    snapshot: DashboardSnapshot,
    fcache: _FontCache,
    tcache: _ThumbnailCache,
) -> None:
    inner = _draw_hud_card(surface, rect, "CAMERA & CONNECTED SENSORS", fcache, accent=CYAN)
    cam = snapshot.camera
    bold = fcache.get(11, bold=True)
    body = fcache.get(11)

    # Top half: Camera status + real thumbnail
    cam_h = round(inner.height * 0.56)
    thumb_w = round(min(inner.width * 0.42, cam_h * 1.35))
    thumb_rect = pygame.Rect(inner.left, inner.top, thumb_w, max(36, cam_h - 6))
    pygame.draw.rect(surface, (4, 10, 16), thumb_rect, border_radius=4)
    border_col = AMBER if time.monotonic() < cam.flash_until else CYAN_DIM
    border_w = 2 if border_col == AMBER else 1
    pygame.draw.rect(surface, border_col, thumb_rect, width=border_w, border_radius=4)

    thumb_surf = tcache.get(cam.last_jpeg)
    if thumb_surf is not None:
        scaled = pygame.transform.smoothscale(
            thumb_surf, (thumb_rect.width - 4, thumb_rect.height - 4)
        )
        surface.blit(scaled, (thumb_rect.left + 2, thumb_rect.top + 2))
    else:
        no_img = body.render("NO PHOTO", True, TEXT_MUTED)
        surface.blit(no_img, no_img.get_rect(center=thumb_rect.center))

    tx = thumb_rect.right + 8
    max_c = max(14, (inner.right - tx) // 7)
    cam_col = GREEN if cam.connected else RED
    surface.blit(bold.render(_ellipsize(cam.status, max_c), True, cam_col), (tx, inner.top))
    if cam.last_capture_ts:
        at_surf = body.render(f"AT: {cam.last_capture_ts}", True, TEXT_MUTED)
        surface.blit(at_surf, (tx, inner.top + 16))
    summary = cam.analysis_summary or "On-demand only"
    for i, line in enumerate(_wrap(summary, max_c)[:3]):
        surface.blit(body.render(line, True, TEXT_PRIMARY), (tx, inner.top + 32 + i * 14))

    # Bottom half: Connected Sensors + Robot Hardware summary
    sy = inner.top + cam_h + 2
    pygame.draw.line(surface, CYAN_DIM, (inner.left, sy - 3), (inner.right, sy - 3), 1)
    hw = snapshot.hardware
    surface.blit(bold.render("ROBOT SENSORS & HARDWARE", True, AMBER), (inner.left, sy))
    sy += 16
    u = hw.ultrasonic
    ldr = hw.ldr
    m = hw.motors
    u_txt = f"{u.distance_cm:.0f}cm@{u.servo_angle}d" if u.distance_cm is not None else "N/C"
    l_txt = f"{ldr.level_label}" if ldr.connected else "N/C"
    m_txt = f"{m.direction.upper()}" if m.connected else "N/C"
    hw_line = f"US:{u_txt}  LDR:{l_txt}  2WD:{m_txt}"
    surface.blit(
        body.render(_ellipsize(hw_line, max(18, inner.width // 7)), True, CYAN_SOFT),
        (inner.left, sy),
    )
    sy += 15
    for sensor in snapshot.sensors[:2]:
        if sy + 14 > inner.bottom:
            break
        scol = AMBER if sensor.status == "Warning" else GREEN
        txt = f"{sensor.name}: {sensor.value}{sensor.unit} [{sensor.status}]"
        line_surf = body.render(_ellipsize(txt, max(18, inner.width // 7)), True, scol)
        surface.blit(line_surf, (inner.left, sy))
        sy += 15


def _draw_logs_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    snapshot: DashboardSnapshot,
    fcache: _FontCache,
    log_scroll: int,
) -> tuple[pygame.Rect, pygame.Rect]:
    inner = _draw_hud_card(
        surface, rect, "AI AGENT ACTIVITY // LIVE EXECUTION LOGS", fcache, accent=CYAN
    )

    # Interactive Pause & Clear buttons in the card header.
    btn_font = fcache.get(11, bold=True)
    clear_btn = pygame.Rect(rect.right - 64, rect.top + 4, 54, 18)
    pause_btn = pygame.Rect(clear_btn.left - 76, rect.top + 4, 70, 18)

    p_col = AMBER if snapshot.logs_paused else CYAN_DIM
    pygame.draw.rect(surface, (12, 26, 38), pause_btn, border_radius=4)
    pygame.draw.rect(surface, p_col, pause_btn, width=1, border_radius=4)
    p_lbl = btn_font.render("RESUME" if snapshot.logs_paused else "PAUSE", True, p_col)
    surface.blit(p_lbl, p_lbl.get_rect(center=pause_btn.center))

    pygame.draw.rect(surface, (12, 26, 38), clear_btn, border_radius=4)
    pygame.draw.rect(surface, CYAN_DIM, clear_btn, width=1, border_radius=4)
    c_lbl = btn_font.render("CLEAR", True, TEXT_MUTED)
    surface.blit(c_lbl, c_lbl.get_rect(center=clear_btn.center))

    # Render newest logs at bottom, with scrollback support.
    line_h = 17
    visible = max(1, inner.height // line_h)
    entries = snapshot.logs
    end = max(0, len(entries) - max(0, log_scroll))
    start = max(0, end - visible)
    shown = entries[start:end]

    font = fcache.get(12)
    max_chars = max(24, (inner.width - 20) // 7)
    y = inner.top
    for entry in shown:
        col = _LOG_COLORS.get(entry.status, BLUE)
        pygame.draw.circle(surface, col, (inner.left + 6, y + 7), 4)
        dur = f" ({entry.duration_ms}ms)" if entry.duration_ms is not None else ""
        text = f"[{entry.timestamp}] {entry.activity}: {entry.description}{dur}"
        surf = font.render(_ellipsize(text, max_chars), True, TEXT_PRIMARY)
        surface.blit(surf, (inner.left + 16, y))
        y += line_h

    return pause_btn, clear_btn


def _ellipsize(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max(1, max_len - 3)] + "..."


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for word in words[1:]:
        if len(cur) + 1 + len(word) <= width:
            cur += " " + word
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def _fmt_uptime(seconds: int) -> str:
    mins, _ = divmod(max(0, seconds), 60)
    hours, mins = divmod(mins, 60)
    days, hours = divmod(hours, 24)
    if days > 0:
        return f"{days}d {hours}h"
    return f"{hours}h {mins}m"


class DashboardWindow:
    """Interactive two-panel futuristic Pygame window."""

    def __init__(
        self,
        width: int,
        height: int,
        fullscreen: bool,
        controller: DashboardController | None = None,
    ) -> None:
        pygame.display.init()
        flags = pygame.FULLSCREEN if fullscreen else pygame.RESIZABLE
        size = (0, 0) if fullscreen else (width, height)
        self._screen = pygame.display.set_mode(size, flags)
        pygame.display.set_caption("BEEBO // AI Robot Control Center")
        if fullscreen:
            pygame.mouse.set_visible(False)
        self._clock = pygame.time.Clock()
        self._fonts = _FontCache()
        self._thumbs = _ThumbnailCache()
        self._controller = controller
        self._active_tab = "OVERVIEW"
        self._hitboxes: dict[str, pygame.Rect] = {}
        self._log_scroll = 0
        self._pause_btn = pygame.Rect(0, 0, 1, 1)
        self._clear_btn = pygame.Rect(0, 0, 1, 1)

    def handle_events(self, store: RobotStateStore) -> bool:
        """Process window, keyboard, and mouse events. Returns True if window should close."""

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return True
                if event.key == pygame.K_p:
                    store.toggle_pause_logs()
                elif event.key == pygame.K_c:
                    store.clear_logs()
                    self._log_scroll = 0
                elif event.key == pygame.K_UP:
                    self._log_scroll = min(150, self._log_scroll + 2)
                elif event.key == pygame.K_DOWN:
                    self._log_scroll = max(0, self._log_scroll - 2)
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                    idx = event.key - pygame.K_1
                    if 0 <= idx < len(TABS):
                        self._switch_tab(TABS[idx])
            elif event.type == pygame.MOUSEWHEEL:
                self._log_scroll = max(0, min(150, self._log_scroll + event.y * 2))
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self._pause_btn.collidepoint(event.pos):
                    store.toggle_pause_logs()
                elif self._clear_btn.collidepoint(event.pos):
                    store.clear_logs()
                    self._log_scroll = 0
                else:
                    self._handle_hitbox_click(event.pos, store)
        return False

    def _switch_tab(self, tab: str) -> None:
        self._active_tab = tab
        if tab == "MEMORY" and self._controller is not None:
            self._controller.refresh_memories()
            self._controller.refresh_files()

    def _handle_hitbox_click(self, pos: tuple[int, int], store: RobotStateStore) -> None:
        for key, rect in list(self._hitboxes.items()):
            if not rect.collidepoint(pos):
                continue
            if key.startswith("tab:"):
                self._switch_tab(key.split(":", 1)[1])
                return
            if self._controller is None:
                return
            if key == "action:upload_file":
                self._controller.open_file_upload_dialog()
            elif key == "action:refresh_memory":
                self._controller.refresh_memories()
                self._controller.refresh_files()
            elif key == "action:scan":
                self._controller.scan_obstacles()
            elif key.startswith("toggle:"):
                comp = key.split(":", 1)[1]
                snap = store.snapshot().hardware
                cur_enabled = getattr(snap, comp).enabled
                self._controller.toggle_hardware(comp, not cur_enabled)
            elif key.startswith("move:"):
                self._controller.move_robot(key.split(":", 1)[1])
            elif key == "cam:left":
                self._controller.nudge_camera(-15, 0)
            elif key == "cam:right":
                self._controller.nudge_camera(15, 0)
            elif key == "cam:up":
                self._controller.nudge_camera(0, 15)
            elif key == "cam:down":
                self._controller.nudge_camera(0, -15)
            elif key == "cam:center":
                self._controller.center_camera()
            elif key.startswith("del_mem:"):
                self._controller.delete_memory(int(key.split(":", 1)[1]))
            elif key.startswith("del_file:"):
                self._controller.delete_file(key.split(":", 1)[1])
            return

    def draw(self, frame: EyeFrame, snapshot: DashboardSnapshot) -> None:
        self._pause_btn, self._clear_btn = draw_dashboard(
            self._screen,
            frame,
            snapshot,
            fonts=self._fonts,
            thumbs=self._thumbs,
            log_scroll=self._log_scroll,
            pause_btn=self._pause_btn,
            clear_btn=self._clear_btn,
            active_tab=self._active_tab,
            hitboxes=self._hitboxes,
        )
        pygame.display.flip()

    def tick(self, fps: int) -> float:
        return self._clock.tick(fps) / 1000

    def close(self) -> None:
        pygame.display.quit()
