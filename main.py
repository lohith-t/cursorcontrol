#!/usr/bin/env python3
"""
EyeCtrl - Eye-Controlled Cursor  (v3.0)
========================================
Control your mouse cursor entirely with your eyes.
Designed for users with motor disabilities.

CONTROLS (focus the camera preview window):
  T         - toggle cursor tracking on / off
  C         - run 5x5 TPS calibration (25 points)
  B         - toggle blink-to-click on / off
  K         - toggle tongue-click on / off
  D         - toggle dwell-click on / off
  S         - toggle scroll lock
  UP / DOWN - increase / decrease scroll sensitivity
  [ / ]     - decrease / increase cursor smoothing
  - / =     - decrease / increase responsiveness (beta)
  Q / ESC   - quit

CLICK METHODS:
  Left-eye blink   -> left click   (cursor FREEZES during blink)
  Right-eye blink  -> right click  (cursor FREEZES during blink)
  Stick out tongue -> left click   (MediaPipe tongueOut blendshape, K to toggle)
  Dwell (1.5 s)    -> left click   (enable with D)

SCROLL:
  Look at top 15% of screen    -> scroll up   (speed proportional to depth)
  Look at bottom 15% of screen -> scroll down
  S = scroll lock toggle

SLEEP / LOCK:
  Both eyes closed 3 s  -> red warning overlay with countdown
  Both eyes closed 30 s -> lock screen

FATIGUE:
  Blink rate, duration, asymmetry, EOR, PERCLOS tracked live.
  Warnings shown in HUD. Data saved to eyectrl.db (SQLite).
  Export: python main.py --export  ->  session_data.csv

macOS NOTE:
  System Settings -> Privacy & Security -> Accessibility -> add Terminal.
"""

import argparse
import csv
import os
import platform
import queue
import sqlite3
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Deque, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

# -- optional MediaPipe Hands (for hand-near-face detection) ------------------
try:
    _mp_hands = mp.solutions.hands
    _HANDS_OK = True
except Exception:
    _HANDS_OK = False

# -- Model paths ---------------------------------------------------------------
_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_DIR, "face_landmarker.task")
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
DB_PATH = os.path.join(_DIR, "eyectrl.db")


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading face landmark model (~3 MB) -- first-run only...")
        result = subprocess.run(
            ["curl", "-L", "--progress-bar", "-o", MODEL_PATH, MODEL_URL],
            check=False,
        )
        if result.returncode != 0 or not os.path.exists(MODEL_PATH):
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            import ssl, urllib.request
            ctx = ssl._create_unverified_context()
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH,
                                       reporthook=lambda *_: None,
                                       context=ctx)
        print("Download complete.\n")


# -- MediaPipe aliases ---------------------------------------------------------
BaseOptions           = mp.tasks.BaseOptions
FaceLandmarker        = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

pyautogui.FAILSAFE = True
pyautogui.PAUSE    = 0
SCREEN_W, SCREEN_H = pyautogui.size()

# -- Landmark indices ----------------------------------------------------------
L_IRIS       = 468;  R_IRIS       = 473
L_EYE_OUTER  = 33;   L_EYE_INNER  = 133
R_EYE_INNER  = 362;  R_EYE_OUTER  = 263
L_EYE_TOP    = 159;  L_EYE_BOTTOM = 145
R_EYE_TOP    = 386;  R_EYE_BOTTOM = 374

EAR_OPEN_THRESH  = 0.23   # EAR = eye considered open
EAR_CLOSE_THRESH = 0.18   # EAR = eye considered closed


# =============================================================================
# Utility
# =============================================================================

class EMA:
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
        self.x: Optional[float] = None
        self.y: Optional[float] = None

    def update(self, x: float, y: float) -> Tuple[float, float]:
        if self.x is None:
            self.x, self.y = x, y
        else:
            a = self.alpha
            self.x = a * x + (1 - a) * self.x
            self.y = a * y + (1 - a) * self.y
        return self.x, self.y  # type: ignore[return-value]

    def reset(self):
        self.x = self.y = None


class OneEuroFilter:
    """Speed-adaptive low-pass filter (Casiez et al., 2012)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.008,
                 d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.d_cutoff   = d_cutoff
        self._x:  Optional[float] = None
        self._dx: float           = 0.0
        self._ts: float           = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt) if dt > 1e-9 else 1.0

    def __call__(self, x: float) -> float:
        now = time.time()
        if self._x is None:
            self._x, self._ts = x, now
            return x
        dt = now - self._ts
        self._ts = now
        if dt <= 0:
            return self._x  # type: ignore[return-value]
        raw_dx   = (x - self._x) / dt
        a_d      = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * raw_dx + (1.0 - a_d) * self._dx
        cutoff   = self.min_cutoff + self.beta * abs(self._dx)
        a        = self._alpha(cutoff, dt)
        self._x  = a * x + (1.0 - a) * self._x
        return self._x  # type: ignore[return-value]

    def reset(self):
        self._x  = None
        self._dx = 0.0


class GazeNormalizer:
    """Auto-calibration fallback when no manual calibration has been done."""
    WARMUP = 90; MAX_BUF = 600; CENTER_ALPHA = 0.005
    SCALE_PCTILE = 80; MIN_RANGE_X = 0.04; MIN_RANGE_Y = 0.03

    def __init__(self):
        self._cx: Optional[float] = None; self._cy: Optional[float] = None
        self._bx: List[float] = [];       self._by: List[float] = []
        self._n: int = 0

    def push(self, gx: float, gy: float):
        self._n += 1
        if self._cx is None:
            self._cx, self._cy = gx, gy
        else:
            a = self.CENTER_ALPHA
            self._cx = a * gx + (1 - a) * self._cx
            self._cy = a * gy + (1 - a) * self._cy
        self._bx.append(gx); self._by.append(gy)
        if len(self._bx) > self.MAX_BUF:
            self._bx = self._bx[-self.MAX_BUF:]
            self._by = self._by[-self.MAX_BUF:]

    @property
    def ready(self) -> bool: return self._n >= self.WARMUP
    @property
    def n(self) -> int: return self._n

    def normalize(self, gx: float, gy: float) -> Tuple[float, float]:
        if not self.ready or self._cx is None:
            return 0.5 + gx * 3.0, 0.5 + gy * 4.0
        rx = max(float(np.percentile([abs(g - self._cx) for g in self._bx],
                                     self.SCALE_PCTILE)), self.MIN_RANGE_X)
        ry = max(float(np.percentile([abs(g - self._cy) for g in self._by],
                                     self.SCALE_PCTILE)), self.MIN_RANGE_Y)
        return (0.5 + (gx - self._cx) * 0.5 / rx,
                0.5 + (gy - self._cy) * 0.5 / ry)

    def reset(self):
        self._cx = self._cy = None; self._bx = []; self._by = []; self._n = 0


# =============================================================================
# TPS Calibration
# =============================================================================

class Calibration:
    """25-point (5x5) Thin-Plate Spline calibration: gaze -> screen pixels."""
    MARGIN = 0.10

    def __init__(self):
        self._gaze:   List[Tuple[float, float]] = []
        self._screen: List[Tuple[float, float]] = []
        self.ready = False

    def grid(self) -> List[Tuple[float, float]]:
        m = self.MARGIN; step = (1.0 - 2 * m) / 4
        pts = [m + i * step for i in range(5)]
        return [(x * SCREEN_W, y * SCREEN_H) for y in pts for x in pts]

    @staticmethod
    def _tps_kernel(r2: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(r2 < 1e-12, 0.0, r2 * np.log(np.maximum(r2, 1e-12)))

    def _build_K(self, pts: np.ndarray) -> np.ndarray:
        n = len(pts); K = np.zeros((n, n))
        for i in range(n):
            d2 = np.sum((pts[i] - pts) ** 2, axis=1)
            K[i] = self._tps_kernel(d2)
        return K

    def fit(self) -> bool:
        n = len(self._gaze)
        if n < 6: return False
        G = np.array(self._gaze, dtype=float)
        S = np.array(self._screen, dtype=float)
        K = self._build_K(G)
        P = np.c_[np.ones(n), G]
        L = np.block([[K, P], [P.T, np.zeros((3, 3))]])
        L[:n, :n] += np.eye(n) * 1e-4
        try:
            px = np.linalg.solve(L, np.r_[S[:, 0], np.zeros(3)])
            py = np.linalg.solve(L, np.r_[S[:, 1], np.zeros(3)])
        except np.linalg.LinAlgError:
            return False
        self._w_x = px[:n]; self._a_x = px[n:]
        self._w_y = py[:n]; self._a_y = py[n:]
        self._ctrl = G; self.ready = True
        return True

    def map(self, gx: float, gy: float) -> Tuple[float, float]:
        if not self.ready:
            return (0.5 + gx * 2.5) * SCREEN_W, (0.5 + gy * 3.0) * SCREEN_H
        q  = np.array([gx, gy])
        d2 = np.sum((self._ctrl - q) ** 2, axis=1)
        k  = self._tps_kernel(d2)
        sx = float(np.dot(self._w_x, k)) + self._a_x[0] + self._a_x[1]*gx + self._a_x[2]*gy
        sy = float(np.dot(self._w_y, k)) + self._a_y[0] + self._a_y[1]*gx + self._a_y[2]*gy
        return sx, sy

    def add(self, screen: Tuple[float, float], gaze: Tuple[float, float]):
        self._screen.append(screen); self._gaze.append(gaze)


# =============================================================================
# EAR helper (shared across subsystems)
# =============================================================================

_CAM_AR = 640.0 / 480.0  # camera aspect ratio for EAR pixel correction

def _ear(lm, top: int, bot: int, left: int, right: int) -> float:
    lp = np.array([lm[left].x,  lm[left].y  * _CAM_AR])
    rp = np.array([lm[right].x, lm[right].y * _CAM_AR])
    tp = np.array([lm[top].x,   lm[top].y   * _CAM_AR])
    bp = np.array([lm[bot].x,   lm[bot].y   * _CAM_AR])
    h  = np.linalg.norm(lp - rp)
    return np.linalg.norm(tp - bp) / h if h > 1e-6 else 0.0

def _both_ears(lm) -> Tuple[float, float]:
    return (_ear(lm, L_EYE_TOP, L_EYE_BOTTOM, L_EYE_OUTER, L_EYE_INNER),
            _ear(lm, R_EYE_TOP, R_EYE_BOTTOM, R_EYE_INNER, R_EYE_OUTER))


# =============================================================================
# Feature A -- Blink Detector  (with cursor-freeze support)
# =============================================================================

class BlinkDetector:
    """
    Detects deliberate single-eye blinks and exposes `any_eye_closed`
    so the main loop can freeze the cursor for the entire duration of a blink.

    WHY FREEZE THE CURSOR:
    When the eyelid descends it physically pushes the iris slightly upward
    (the Listing-Bell phenomenon). MediaPipe picks this up as a sudden upward
    iris movement, making the cursor jump every time you blink. By holding
    the last known position whenever EAR drops below EAR_CLOSE_THRESH, we
    eliminate this artifact entirely -- the cursor simply stays put and
    resumes from the same pixel the moment the eye reopens.
    """
    MIN_MS   = 80
    MAX_MS   = 400
    COOLDOWN = 0.55

    def __init__(self):
        self._l_closed_at: Optional[float] = None
        self._r_closed_at: Optional[float] = None
        self._last_click:  float           = 0.0
        self.any_eye_closed: bool          = False
        self.last_l_dur_ms:  float         = 0.0
        self.last_r_dur_ms:  float         = 0.0

    def update(self, lm) -> List[str]:
        now       = time.time()
        l_ear, r_ear = _both_ears(lm)
        l_closed  = l_ear < EAR_CLOSE_THRESH
        r_closed  = r_ear < EAR_CLOSE_THRESH
        self.any_eye_closed = l_closed or r_closed

        if l_closed and self._l_closed_at is None: self._l_closed_at = now
        if r_closed and self._r_closed_at is None: self._r_closed_at = now

        actions: List[str] = []
        if now - self._last_click < self.COOLDOWN:
            if not l_closed: self._l_closed_at = None
            if not r_closed: self._r_closed_at = None
            return actions

        if not l_closed and self._l_closed_at is not None:
            dur = (now - self._l_closed_at) * 1000
            self.last_l_dur_ms = dur
            self._l_closed_at  = None
            if self.MIN_MS <= dur <= self.MAX_MS and not r_closed:
                actions.append("left_click")

        if not r_closed and self._r_closed_at is not None:
            dur = (now - self._r_closed_at) * 1000
            self.last_r_dur_ms = dur
            self._r_closed_at  = None
            if self.MIN_MS <= dur <= self.MAX_MS and not l_closed:
                actions.append("right_click")

        if actions: self._last_click = now
        return actions


# =============================================================================
# Feature B -- Tongue Click  (MediaPipe tongueOut blendshape)
# =============================================================================

class TongueClickDetector:
    """
    Fires a left-click when the user sticks out their tongue.

    MediaPipe FaceLandmarker outputs 52 ARKit-compatible blendshape scores;
    one of them is "tongueOut" (0.0-1.0).  We require the score to exceed
    THRESHOLD for MIN_MS-MAX_MS milliseconds before firing, preventing
    accidental triggers from lip movements, yawning, or talking.

    Requires output_face_blendshapes=True in FaceLandmarkerOptions.
    Toggle with the K key.
    """
    THRESHOLD = 0.35   # tongueOut score to trigger (0-1)
    MIN_MS    = 120    # must be out this long (ms)
    MAX_MS    = 800    # longer = user just has it out, not clicking
    COOLDOWN  = 0.8    # seconds between tongue clicks

    def __init__(self):
        self._out_at:    Optional[float] = None
        self._last_click: float         = 0.0
        self.enabled = True

    def update(self, blendshapes) -> bool:
        """Returns True if a click should fire this frame."""
        if not self.enabled or blendshapes is None:
            return False
        now   = time.time()
        score = next((bs.score for bs in blendshapes
                      if bs.category_name == "tongueOut"), 0.0)
        tongue_out = score >= self.THRESHOLD
        if tongue_out and self._out_at is None:
            self._out_at = now
        fired = False
        if not tongue_out and self._out_at is not None:
            dur_ms       = (now - self._out_at) * 1000
            self._out_at = None
            if (self.MIN_MS <= dur_ms <= self.MAX_MS
                    and now - self._last_click >= self.COOLDOWN):
                fired            = True
                self._last_click = now
        return fired


# =============================================================================
# Feature C -- Gaze-Zone Scroller
# =============================================================================

class GazeScroller:
    """
    Scrolls when gaze is in the top or bottom 15% of the screen.

    Speed is proportional to how deep into the zone the gaze is:
      - At the zone boundary (15% line): slowest scroll
      - At the screen edge (0% / 100%): fastest scroll

    S key toggles scroll lock (freeze scrolling to read without drift).
    UP/DOWN keys adjust sensitivity multiplier.
    """
    ZONE_FRAC = 0.15     # top and bottom trigger zone fraction
    BASE_RATE = 0.030    # seconds between ticks at zone edge (slowest)
    MIN_RATE  = 0.008    # seconds between ticks at screen edge (fastest)

    def __init__(self):
        self.locked      = False
        self.sensitivity = 1.0
        self._last_tick  = 0.0

    def update(self, fy: float):
        """Call each frame with the filtered screen-y pixel position."""
        if self.locked:
            return
        now       = time.time()
        zone_px   = SCREEN_H * self.ZONE_FRAC
        direction = 0
        depth     = 0.0

        if fy < zone_px:
            direction = 1                                # scroll up
            depth     = 1.0 - fy / zone_px
        elif fy > SCREEN_H - zone_px:
            direction = -1                               # scroll down
            depth     = (fy - (SCREEN_H - zone_px)) / zone_px

        if direction == 0:
            return

        interval = max(self.MIN_RATE,
                       self.BASE_RATE * (1.0 - depth * 0.85) / self.sensitivity)
        if now - self._last_tick >= interval:
            pyautogui.scroll(direction * 3)
            self._last_tick = now

    def adjust_sensitivity(self, delta: float):
        self.sensitivity = max(0.2, min(5.0, self.sensitivity + delta))


# =============================================================================
# Feature D -- Eye-Close Sleep/Lock Guard
# =============================================================================

class SleepGuard:
    """
    Monitors sustained bilateral eye closure.

    Timeline:
      t=0    -> both eyes close
      t=3s   -> red warning overlay appears with countdown
      t=30s  -> computer lock / sleep triggered
      any key or eyes open -> countdown cancelled at any point
    """
    WARN_SECS  = 3.0
    SLEEP_SECS = 30.0

    def __init__(self):
        self._both_closed_at: Optional[float] = None
        self.warning_active  = False
        self.countdown       = 0.0     # seconds remaining until lock
        self._triggered      = False

    def update(self, lm) -> bool:
        """Returns True if warning overlay should be displayed."""
        l_ear, r_ear = _both_ears(lm)
        both_closed  = l_ear < EAR_CLOSE_THRESH and r_ear < EAR_CLOSE_THRESH

        if both_closed:
            if self._both_closed_at is None:
                self._both_closed_at = time.time()
            elapsed              = time.time() - self._both_closed_at
            self.warning_active  = elapsed >= self.WARN_SECS
            self.countdown       = max(0.0, self.SLEEP_SECS - elapsed)
            if elapsed >= self.SLEEP_SECS and not self._triggered:
                self._triggered = True
                self._lock_screen()
        else:
            self.cancel()

        return self.warning_active

    def cancel(self):
        self._both_closed_at = None
        self.warning_active  = False
        self.countdown       = 0.0
        self._triggered      = False

    @staticmethod
    def _lock_screen():
        print("  Both eyes closed 30s -- locking screen...")
        try:
            os_name = platform.system()
            if os_name == "Darwin":
                subprocess.Popen(["pmset", "sleepnow"])
            elif os_name == "Windows":
                subprocess.Popen(["rundll32", "user32.dll,LockWorkStation"])
            elif os_name == "Linux":
                for cmd in [["xdg-screensaver", "lock"],
                             ["gnome-screensaver-command", "--lock"],
                             ["xscreensaver-command", "-lock"]]:
                    if subprocess.run(["which", cmd[0]],
                                      capture_output=True).returncode == 0:
                        subprocess.Popen(cmd)
                        break
        except Exception as e:
            print(f"  Lock failed: {e}")


# =============================================================================
# Feature E -- Blink Metrics + SQLite Database
# =============================================================================

class BlinkMetricsDB:
    """
    Per-session blink statistics with SQLite storage and HUD warnings.

    Tracked metrics:
      Blinks per minute   warn if < 8 (staring) or > 30 (irritation)
      Avg blink duration  warn if > 500 ms (fatigue indicator)
      L/R asymmetry       warn if > 30% difference (strain / nerve signal)
      Total blinks        always logged

    CLI export: python main.py --export -> session_data.csv
    """
    RATE_WARN_LOW  = 8
    RATE_WARN_HIGH = 30
    DUR_WARN_MS    = 500
    ASYM_WARN      = 0.30

    def __init__(self):
        self._session_start = time.time()
        self._session_id    = int(self._session_start)
        self._blinks_l: List[float] = []    # durations of left blinks (ms)
        self._blinks_r: List[float] = []    # durations of right blinks (ms)
        self._ts_all:   List[float] = []    # timestamps of all blinks
        self.active_warning: str    = ""
        self._last_check            = 0.0
        self._db = self._init_db()

    def _init_db(self):
        db = sqlite3.connect(DB_PATH, check_same_thread=False)
        db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id   INTEGER PRIMARY KEY,
                start_ts     REAL,
                end_ts       REAL,
                total_blinks INTEGER,
                avg_bpm      REAL,
                avg_dur_ms   REAL,
                asym_pct     REAL
            );
            CREATE TABLE IF NOT EXISTS blinks (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                ts         REAL,
                eye        TEXT,
                dur_ms     REAL
            );
            CREATE TABLE IF NOT EXISTS fatigue_events (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                ts         REAL,
                event_type TEXT,
                value      REAL
            );
        """)
        db.commit()
        return db

    def record_blink(self, eye: str, dur_ms: float):
        """eye = 'L' or 'R'"""
        now = time.time()
        self._ts_all.append(now)
        (self._blinks_l if eye == "L" else self._blinks_r).append(dur_ms)
        self._db.execute(
            "INSERT INTO blinks (session_id,ts,eye,dur_ms) VALUES (?,?,?,?)",
            (self._session_id, now, eye, dur_ms))
        self._db.commit()

    def record_fatigue_event(self, event_type: str, value: float = 0.0):
        self._db.execute(
            "INSERT INTO fatigue_events (session_id,ts,event_type,value) "
            "VALUES (?,?,?,?)",
            (self._session_id, time.time(), event_type, value))
        self._db.commit()

    def check_warnings(self):
        """Re-evaluate every 10 s and update active_warning."""
        now = time.time()
        if now - self._last_check < 10.0:
            return
        self._last_check = now
        warns = []

        # BPM (count blinks in the last 60 s)
        bpm = sum(1 for t in self._ts_all if now - t <= 60.0)
        if bpm < self.RATE_WARN_LOW:
            warns.append(f"Low blink rate ({bpm}/min) -- look away for 20s")
        elif bpm > self.RATE_WARN_HIGH:
            warns.append(f"High blink rate ({bpm}/min) -- eye irritation?")

        # Average duration
        all_durs = self._blinks_l + self._blinks_r
        if all_durs:
            avg = sum(all_durs) / len(all_durs)
            if avg > self.DUR_WARN_MS:
                warns.append(f"Long blinks ({avg:.0f}ms avg) -- fatigue?")

        # Left/right asymmetry
        nl, nr = len(self._blinks_l), len(self._blinks_r)
        if nl + nr >= 10:
            asym = abs(nl - nr) / (nl + nr)
            if asym > self.ASYM_WARN:
                warns.append(f"Blink asymmetry {asym*100:.0f}% -- check strain")

        self.active_warning = ("! " + warns[0]) if warns else ""

    def save_session(self):
        now      = time.time()
        total    = len(self._blinks_l) + len(self._blinks_r)
        elapsed  = max((now - self._session_start) / 60.0, 0.01)
        bpm      = total / elapsed
        all_durs = self._blinks_l + self._blinks_r
        avg_dur  = sum(all_durs) / len(all_durs) if all_durs else 0.0
        nl, nr   = len(self._blinks_l), len(self._blinks_r)
        asym     = abs(nl - nr) / (nl + nr) if (nl + nr) > 0 else 0.0
        self._db.execute(
            "INSERT OR REPLACE INTO sessions "
            "(session_id,start_ts,end_ts,total_blinks,avg_bpm,avg_dur_ms,asym_pct) "
            "VALUES (?,?,?,?,?,?,?)",
            (self._session_id, self._session_start, now,
             total, bpm, avg_dur, asym))
        self._db.commit()
        self._db.close()
        print(f"\n  Session saved -> {DB_PATH}")
        print(f"  Blinks: {total}  BPM: {bpm:.1f}  "
              f"AvgDur: {avg_dur:.0f}ms  Asym: {asym*100:.1f}%")

    @staticmethod
    def export_csv(out_path: str = "session_data.csv"):
        if not os.path.exists(DB_PATH):
            print("No database found -- run the app first.")
            return
        db   = sqlite3.connect(DB_PATH)
        rows = db.execute("SELECT * FROM sessions ORDER BY start_ts").fetchall()
        db.close()
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["session_id","start_ts","end_ts","total_blinks",
                        "avg_bpm","avg_dur_ms","asym_pct"])
            w.writerows(rows)
        print(f"Exported {len(rows)} sessions -> {out_path}")


# =============================================================================
# Feature F -- Fatigue Detection Engine
# =============================================================================

class FatigueEngine:
    """
    Composite Fatigue Score (0-100) from four independent signals:

    1. EOR (Eye Openness Ratio)
       Rolling 5-min mean EAR vs the open baseline.
       Drooping eyelids = EOR trending down = fatigue component.

    2. PERCLOS
       Percentage of time eyes are < 80% open over a 3-min window.
       This is the clinical standard for drowsiness detection (NHTSA).
       PERCLOS >= 15% is considered clinically impaired.

    3. Squint detection
       EAR between CLOSE_THRESH and a narrow threshold, sustained > 40%
       of recent frames.  Indicates eye strain from poor lighting.

    4. Hand-near-face
       MediaPipe Hands runs in a background thread.
       Any hand visible in the frame is treated as a potential eye-rub event,
       which is a well-established fatigue / irritation signal.

    Score breakdown:
      EOR component   : 0-40 pts
      PERCLOS         : 0-40 pts
      Squint          : 0-10 pts
      Hand near face  : 0-10 pts
    """
    EOR_WIN_S     = 300    # 5 min EOR window
    PERCLOS_WIN_S = 180    # 3 min PERCLOS window
    SQUINT_EAR    = 0.22   # below open, above close = squint range
    SQUINT_FRAC   = 0.40   # >40% of recent frames squinting -> warn

    def __init__(self):
        self._ear_buf:     Deque[Tuple[float, float]] = deque()
        self._perclos_buf: Deque[Tuple[float, float]] = deque()
        self._squint_buf:  Deque[Tuple[float, bool]]  = deque()

        self.score          = 0.0
        self.eor            = 1.0
        self.perclos        = 0.0
        self.squint_active  = False
        self.hand_near_face = False
        self.label          = ""

        self._hand_q:      queue.Queue    = queue.Queue(maxsize=2)
        self._hand_result: Optional[bool] = None

        if _HANDS_OK:
            threading.Thread(target=self._hand_worker, daemon=True).start()

    def _hand_worker(self):
        """Background thread: detect hands in frames from the queue."""
        hands = _mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                                min_detection_confidence=0.5,
                                min_tracking_confidence=0.4)
        while True:
            try:
                frame = self._hand_q.get(timeout=1.0)
            except queue.Empty:
                continue
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            self._hand_result = bool(result.multi_hand_landmarks)

    def push_frame(self, frame: np.ndarray):
        """Send frame to background hand detector (non-blocking)."""
        if not _HANDS_OK:
            return
        try:
            self._hand_q.put_nowait(frame)
        except queue.Full:
            pass

    def update(self, lm) -> None:
        now          = time.time()
        l_ear, r_ear = _both_ears(lm)
        mean_ear     = (l_ear + r_ear) / 2.0

        # --- EOR rolling buffer ---
        self._ear_buf.append((now, mean_ear))
        while self._ear_buf and now - self._ear_buf[0][0] > self.EOR_WIN_S:
            self._ear_buf.popleft()
        self.eor = (sum(v for _, v in self._ear_buf) / len(self._ear_buf)
                    if self._ear_buf else 1.0)

        # --- PERCLOS: % frames where EAR < 80% of open threshold ---
        thr = EAR_OPEN_THRESH * 0.80
        self._perclos_buf.append((now, float(mean_ear < thr)))
        while self._perclos_buf and now - self._perclos_buf[0][0] > self.PERCLOS_WIN_S:
            self._perclos_buf.popleft()
        self.perclos = (sum(v for _, v in self._perclos_buf) / len(self._perclos_buf)
                        if self._perclos_buf else 0.0)

        # --- Squint ---
        squinting = EAR_CLOSE_THRESH < mean_ear < self.SQUINT_EAR
        self._squint_buf.append((now, squinting))
        while self._squint_buf and now - self._squint_buf[0][0] > 60.0:
            self._squint_buf.popleft()
        if self._squint_buf:
            sq_frac            = sum(v for _, v in self._squint_buf) / len(self._squint_buf)
            self.squint_active = sq_frac > self.SQUINT_FRAC

        # --- Hand (updated asynchronously from background thread) ---
        if self._hand_result is not None:
            self.hand_near_face = self._hand_result

        # --- Composite score ---
        eor_score     = max(0.0, (1.0 - self.eor / EAR_OPEN_THRESH)) * 40.0
        perclos_score = min(1.0, self.perclos / 0.15) * 40.0
        squint_score  = 10.0 if self.squint_active  else 0.0
        hand_score    = 10.0 if self.hand_near_face else 0.0
        self.score    = min(100.0, eor_score + perclos_score + squint_score + hand_score)

        # --- Label ---
        if   self.score >= 70:       self.label = f"FATIGUE {self.score:.0f}/100 -- take a break!"
        elif self.score >= 45:       self.label = f"Fatigue {self.score:.0f}/100"
        elif self.squint_active:     self.label = "Squinting -- check lighting"
        elif self.hand_near_face:    self.label = "Hand near face detected"
        else:                        self.label = ""


# =============================================================================
# Main Application
# =============================================================================

class EyeCursorApp:

    CAM_INDEX      = 0
    GAZE_ALPHA     = 0.30
    CURSOR_CUTOFF  = 1.2
    CURSOR_BETA    = 0.008
    CUTOFF_STEP    = 0.2
    BETA_STEP      = 0.002
    CORNER_MARGIN  = 10
    DWELL_SECS     = 1.5
    DWELL_RADIUS   = 45
    CALIB_HOLD_S   = 1.8
    CALIB_GATHER_S = 1.5
    HAND_EVERY_N   = 5      # push a frame to the hand detector every N frames

    def __init__(self):
        _ensure_model()

        self.cap = cv2.VideoCapture(self.CAM_INDEX)
        if not self.cap.isOpened():
            sys.exit("ERROR: Cannot open webcam.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        opts = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,   # required for tongue detection
        )
        self.landmarker = FaceLandmarker.create_from_options(opts)
        self._t0 = time.time()

        # All subsystems
        self.calib       = Calibration()
        self.gaze_ema    = EMA(self.GAZE_ALPHA)
        self.cursor_fx   = OneEuroFilter(self.CURSOR_CUTOFF, self.CURSOR_BETA)
        self.cursor_fy   = OneEuroFilter(self.CURSOR_CUTOFF, self.CURSOR_BETA)
        self.gaze_norm   = GazeNormalizer()
        self.blinker     = BlinkDetector()
        self.tongue      = TongueClickDetector()
        self.scroller    = GazeScroller()
        self.sleep_guard = SleepGuard()
        self.metrics     = BlinkMetricsDB()
        self.fatigue     = FatigueEngine()

        self.tracking  = False
        self.blink_on  = True
        self.dwell_on  = False

        self.dwell_pos:   Optional[Tuple[int, int]] = None
        self.dwell_start: Optional[float]           = None

        # Last-known-good cursor position; held still during blinks
        self._last_fx: int = SCREEN_W // 2
        self._last_fy: int = SCREEN_H // 2

        self._status      = "Press T to start tracking"
        self._frame_count = 0

    # -------------------------------------------------------------------------
    def _gaze_from(self, lm) -> Tuple[float, float]:
        """IOC-normalised gaze with asymmetric vertical correction."""
        iris_x = (lm[L_IRIS].x + lm[R_IRIS].x) / 2.0
        iris_y = (lm[L_IRIS].y + lm[R_IRIS].y) / 2.0
        ref_x  = (lm[L_EYE_OUTER].x + lm[L_EYE_INNER].x +
                  lm[R_EYE_INNER].x  + lm[R_EYE_OUTER].x) / 4.0
        ref_y  = (lm[L_EYE_OUTER].y + lm[L_EYE_INNER].y +
                  lm[R_EYE_INNER].y  + lm[R_EYE_OUTER].y) / 4.0
        ioc    = max(abs(lm[R_EYE_OUTER].x - lm[L_EYE_OUTER].x), 1e-6)
        gx     = (iris_x - ref_x) / ioc
        raw_gy = (iris_y - ref_y) / ioc
        # Downward gaze amplification (eyes rotate less down than up physically)
        gy     = raw_gy * (1.28 if raw_gy > 0 else 1.0)
        return gx, gy

    def _detect(self, bgr_frame):
        """Returns (landmarks, blendshapes) or (None, None)."""
        rgb    = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms  = int((time.time() - self._t0) * 1000)
        result = self.landmarker.detect_for_video(mp_img, ts_ms)
        if result.face_landmarks:
            bs = result.face_blendshapes[0] if result.face_blendshapes else None
            return result.face_landmarks[0], bs
        return None, None

    # -------------------------------------------------------------------------
    def _run_calibration(self):
        self.calib = Calibration()
        self.gaze_ema.reset(); self.cursor_fx.reset(); self.cursor_fy.reset()

        win = "EyeCtrl -- Calibration"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        targets = self.calib.grid()
        n_pts   = len(targets)

        for pt_idx, (tx, ty) in enumerate(targets):
            samples: List[Tuple[float, float]] = []
            phase       = "hold"
            phase_start = time.time()
            pt_ema      = EMA(alpha=self.GAZE_ALPHA)
            extra_hold  = 0.4 if ty > SCREEN_H * 0.75 else 0.0
            hold_time   = self.CALIB_HOLD_S + extra_hold

            while True:
                ret, frame = self.cap.read()
                if not ret: continue
                frame   = cv2.flip(frame, 1)
                canvas  = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
                elapsed = time.time() - phase_start

                cv2.putText(canvas,
                    f"Point {pt_idx+1}/{n_pts}  --  hold gaze on dot  |  ESC to cancel",
                    (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180,180,180), 2)
                cv2.putText(canvas, f"Row {pt_idx//5+1}/5   Col {pt_idx%5+1}/5",
                    (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140,140,140), 1)

                cx, cy = int(tx), int(ty)
                if phase == "hold":
                    prog = min(elapsed / hold_time, 1.0)
                    col  = (0, int(220 * prog), int(220 * (1-prog)))
                    cv2.ellipse(canvas, (cx,cy), (32,32), -90, 0, int(360*prog), col, 3)
                    cv2.circle(canvas, (cx,cy), 10, (255,255,255), -1)
                else:
                    cv2.circle(canvas, (cx,cy), 14, (0,255,100), -1)
                    cv2.putText(canvas, "Recording...",
                        (cx-60, cy-38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,100), 2)

                bar_w = int(SCREEN_W * pt_idx / n_pts)
                cv2.rectangle(canvas, (0, SCREEN_H-8), (bar_w, SCREEN_H), (0,180,80), -1)
                cv2.imshow(win, canvas)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    cv2.destroyWindow(win); return False

                lm, _ = self._detect(frame)
                if lm is None:
                    if phase == "hold": phase_start = time.time(); pt_ema.reset()
                    continue

                gx, gy   = self._gaze_from(lm)
                sgx, sgy = pt_ema.update(gx, gy)

                if phase == "hold" and elapsed >= hold_time:
                    phase = "gather"; phase_start = time.time()
                if phase == "gather":
                    samples.append((sgx, sgy))
                    if time.time() - phase_start >= self.CALIB_GATHER_S:
                        break

            if samples:
                xs = np.array([s[0] for s in samples])
                ys = np.array([s[1] for s in samples])

                def _rm(v):
                    if len(v) < 4: return float(np.mean(v))
                    q1, q3 = np.percentile(v, [25, 75])
                    iqr    = max(q3-q1, 1e-9)
                    keep   = np.abs(v - np.median(v)) <= 2.0*iqr
                    return float(np.mean(v[keep])) if keep.any() else float(np.median(v))

                self.calib.add((tx, ty), (_rm(xs), _rm(ys)))

        success = self.calib.fit()
        canvas  = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
        msg     = "Calibration complete!" if success else "Calibration failed."
        cv2.putText(canvas, msg, (30, SCREEN_H//2-20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0,255,100) if success else (0,80,255), 2)
        cv2.putText(canvas, "Press any key to continue...",
                    (30, SCREEN_H//2+45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180,180,180), 2)
        cv2.imshow(win, canvas); cv2.waitKey(0); cv2.destroyWindow(win)
        return success

    # -------------------------------------------------------------------------
    def _draw_sleep_warning(self, img, countdown: float):
        overlay = img.copy()
        cv2.rectangle(overlay, (0,0), (img.shape[1], img.shape[0]), (0,0,140), -1)
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
        cv2.putText(img, "BOTH EYES CLOSED",
                    (9, img.shape[0]//2-22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.60, (0,60,255), 2)
        cv2.putText(img, f"Screen locks in {int(countdown)+1}s  --  open eyes to cancel",
                    (9, img.shape[0]//2+6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (80,80,255), 1)

    # -------------------------------------------------------------------------
    def run(self):
        self._print_banner()
        win = "EyeCtrl -- Camera Preview"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 420, 330)

        while True:
            ret, frame = self.cap.read()
            if not ret: continue
            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            self._frame_count += 1

            lm, blendshapes = self._detect(frame)
            preview         = frame.copy()
            sleep_warn      = False

            if lm is not None:
                # Draw iris markers
                for idx in (L_IRIS, R_IRIS):
                    px, py = int(lm[idx].x * w), int(lm[idx].y * h)
                    cv2.circle(preview, (px,py), 6, (0,230,0), -1)
                    cv2.circle(preview, (px,py), 6, (0,255,0),  1)

                # Gaze -> screen coords
                raw_gx, raw_gy = self._gaze_from(lm)
                self.gaze_norm.push(raw_gx, raw_gy)
                sgx, sgy = self.gaze_ema.update(raw_gx, raw_gy)

                if self.calib.ready:
                    sx, sy = self.calib.map(sgx, sgy)
                else:
                    nx, ny = self.gaze_norm.normalize(sgx, sgy)
                    sx, sy = nx * SCREEN_W, ny * SCREEN_H

                m  = float(self.CORNER_MARGIN)
                sx = max(m, min(float(SCREEN_W-1)-m, sx))
                sy = max(m, min(float(SCREEN_H-1)-m, sy))

                # Always run blinker (need any_eye_closed even if blink_on=False)
                blink_actions = self.blinker.update(lm)

                # CURSOR FREEZE during blink
                # Eyelid descent shifts the iris landmark upward (Listing-Bell)
                # causing a visible cursor jump. Hold the last position instead.
                if not self.blinker.any_eye_closed:
                    fx = int(self.cursor_fx(sx))
                    fy = int(self.cursor_fy(sy))
                    self._last_fx = fx
                    self._last_fy = fy
                else:
                    fx = self._last_fx
                    fy = self._last_fy

                # Sleep guard
                sleep_warn = self.sleep_guard.update(lm)

                # Fatigue engine (hand check every N frames to save CPU)
                if self._frame_count % self.HAND_EVERY_N == 0:
                    self.fatigue.push_frame(frame)
                self.fatigue.update(lm)
                self.metrics.check_warnings()

                if self.tracking:
                    pyautogui.moveTo(fx, fy, _pause=False)
                    self._status = f"Tracking  ({fx}, {fy})"

                    # Blink clicks
                    if self.blink_on:
                        for action in blink_actions:
                            if action == "left_click":
                                self.metrics.record_blink("L", self.blinker.last_l_dur_ms)
                                pyautogui.click(button="left")
                                self._status = f"LEFT CLICK  ({fx},{fy})"
                                print(f"  <- Left click at ({fx}, {fy})")
                            elif action == "right_click":
                                self.metrics.record_blink("R", self.blinker.last_r_dur_ms)
                                pyautogui.click(button="right")
                                self._status = f"RIGHT CLICK  ({fx},{fy})"
                                print(f"  -> Right click at ({fx}, {fy})")

                    # Tongue click
                    if self.tongue.update(blendshapes):
                        pyautogui.click(button="left")
                        self._status = f"TONGUE CLICK  ({fx},{fy})"
                        print(f"  Tongue click at ({fx}, {fy})")

                    # Dwell click
                    if self.dwell_on:
                        if self.dwell_pos is None:
                            self.dwell_pos   = (fx, fy)
                            self.dwell_start = time.time()
                        else:
                            dist = np.hypot(fx-self.dwell_pos[0], fy-self.dwell_pos[1])
                            if dist > self.DWELL_RADIUS:
                                self.dwell_pos   = (fx, fy)
                                self.dwell_start = time.time()
                            elif time.time()-self.dwell_start >= self.DWELL_SECS:
                                pyautogui.click()
                                self._status = f"DWELL CLICK  ({fx},{fy})"
                                print(f"  . Dwell click at ({fx}, {fy})")
                                self.dwell_start = time.time() + 1.2

                    # Gaze-zone scrolling
                    self.scroller.update(float(fy))

                else:
                    self._status   = "Tracking OFF  (press T)"
                    self.dwell_pos = None

            else:
                self.sleep_guard.cancel()
                self.gaze_ema.reset()
                self.cursor_fx.reset()
                self.cursor_fy.reset()
                self.dwell_pos = None
                self._status   = "No face detected..."

            if sleep_warn:
                self._draw_sleep_warning(preview, self.sleep_guard.countdown)
            self._draw_hud(preview, h, w)
            cv2.imshow(win, preview)

            key = cv2.waitKey(1) & 0xFF
            if sleep_warn and key != 255:
                self.sleep_guard.cancel()
            self._handle_key(key)
            if key in (ord("q"), 27):
                break

        self.metrics.save_session()
        self.cap.release()
        cv2.destroyAllWindows()
        self.landmarker.close()
        print("\nEyeCtrl closed. Goodbye!")

    # -------------------------------------------------------------------------
    def _handle_key(self, key: int):
        if   key == ord("t"):
            self.tracking = not self.tracking; self.dwell_pos = None
            print(f"  Tracking: {'ON' if self.tracking else 'OFF'}")
        elif key == ord("c"):
            was = self.tracking; self.tracking = False
            self._run_calibration()
            self.gaze_ema.reset(); self.cursor_fx.reset(); self.cursor_fy.reset()
            self.tracking = was
        elif key == ord("b"):
            self.blink_on = not self.blink_on
            print(f"  Blink-click: {'ON' if self.blink_on else 'OFF'}")
        elif key == ord("k"):
            self.tongue.enabled = not self.tongue.enabled
            print(f"  Tongue-click: {'ON' if self.tongue.enabled else 'OFF'}")
        elif key == ord("d"):
            self.dwell_on = not self.dwell_on; self.dwell_pos = None
            print(f"  Dwell-click: {'ON' if self.dwell_on else 'OFF'}")
        elif key == ord("s"):
            self.scroller.locked = not self.scroller.locked
            print(f"  Scroll lock: {'LOCKED' if self.scroller.locked else 'unlocked'}")
        elif key == 82:   # UP arrow (OpenCV keycode)
            self.scroller.adjust_sensitivity(0.2)
            print(f"  Scroll sensitivity: {self.scroller.sensitivity:.1f}x")
        elif key == 84:   # DOWN arrow
            self.scroller.adjust_sensitivity(-0.2)
            print(f"  Scroll sensitivity: {self.scroller.sensitivity:.1f}x")
        elif key == ord("]"):
            c = min(5.0, self.cursor_fx.min_cutoff + self.CUTOFF_STEP)
            self.cursor_fx.min_cutoff = self.cursor_fy.min_cutoff = c
            print(f"  Cutoff: {c:.1f} Hz")
        elif key == ord("["):
            c = max(0.1, self.cursor_fx.min_cutoff - self.CUTOFF_STEP)
            self.cursor_fx.min_cutoff = self.cursor_fy.min_cutoff = c
            print(f"  Cutoff: {c:.1f} Hz")
        elif key == ord("="):
            b = min(0.05, self.cursor_fx.beta + self.BETA_STEP)
            self.cursor_fx.beta = self.cursor_fy.beta = b
            print(f"  Beta: {b:.4f}")
        elif key == ord("-"):
            b = max(0.001, self.cursor_fx.beta - self.BETA_STEP)
            self.cursor_fx.beta = self.cursor_fy.beta = b
            print(f"  Beta: {b:.4f}")

    # -------------------------------------------------------------------------
    def _draw_hud(self, img, h: int, w: int):
        if   self.calib.ready:       cal = "TPS-Cal"
        elif self.gaze_norm.ready:   cal = "AutoCal"
        else:                        cal = f"Init({self.gaze_norm.n}/{self.gaze_norm.WARMUP})"

        fs    = self.fatigue.score
        f_col = (0, max(0, int(255*(1-fs/100))), max(0, int(255*fs/100)))
        scr   = "SCR:LOCK" if self.scroller.locked else f"SCR:{self.scroller.sensitivity:.1f}x"

        lines: List[Tuple[str, tuple]] = [
            (self._status,                                              (0, 220, 80)),
            (f"Track:{'ON' if self.tracking else 'OFF'}  {cal}  "
             f"Blink:{'ON' if self.blink_on else 'off'}  "
             f"Tongue:{'ON' if self.tongue.enabled else 'off'}  "
             f"Dwell:{'ON' if self.dwell_on else 'off'}",              (180, 180, 180)),
            (f"{scr}  Cut:{self.cursor_fx.min_cutoff:.1f}  "
             f"Beta:{self.cursor_fx.beta:.3f}  "
             f"PERCLOS:{self.fatigue.perclos*100:.0f}%",               (160, 160, 160)),
        ]
        if self.fatigue.label:
            lines.append((self.fatigue.label, f_col))
        if self.metrics.active_warning:
            lines.append((self.metrics.active_warning,                 (0, 180, 255)))
        lines.append(
            ("C=Cal T=Track B=Blink K=Tongue D=Dwell S=SCRLk UP/DN=Spd Q=Quit",
             (110, 110, 110)))

        for i, (text, colour) in enumerate(lines):
            y = 20 + i * 20
            cv2.putText(img, text, (9, y+1), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0,0,0), 2)
            cv2.putText(img, text, (9, y),   cv2.FONT_HERSHEY_SIMPLEX, 0.38, colour,  1)

    @staticmethod
    def _print_banner():
        print()
        print("+==========================================================+")
        print("|        EyeCtrl -- Eye-Controlled Cursor  v3.0           |")
        print("|==========================================================|")
        print(f"|  Screen: {SCREEN_W} x {SCREEN_H}".ljust(59) + "|")
        print("|==========================================================|")
        print("|  T  -- tracking on/off     C  -- calibrate (5x5 TPS)   |")
        print("|  B  -- blink click         K  -- tongue click            |")
        print("|  D  -- dwell click         S  -- scroll lock toggle      |")
        print("|  UP/DN -- scroll speed     [/] -- smooth    -/= -- beta |")
        print("|==========================================================|")
        print("|  LEFT BLINK  -> left click   (cursor freezes during)    |")
        print("|  RIGHT BLINK -> right click  (cursor freezes during)    |")
        print("|  TONGUE OUT  -> left click   (K to toggle)              |")
        print("|  DWELL 1.5s  -> left click   (D to enable)              |")
        print("|==========================================================|")
        print("|  SCROLL: gaze into top/bottom 15% of screen             |")
        print("|  SLEEP:  both eyes closed 3s -> warn, 30s -> lock       |")
        print("|  FATIGUE: EOR + PERCLOS + squint + hand tracked live    |")
        print("|  DB: eyectrl.db   Export: python main.py --export       |")
        print("+==========================================================+")
        print()


# =============================================================================
# Entry point
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="EyeCtrl v3.0")
    ap.add_argument("--export", action="store_true",
                    help="Export session DB to session_data.csv and exit")
    args = ap.parse_args()
    if args.export:
        BlinkMetricsDB.export_csv()
        return
    EyeCursorApp().run()


if __name__ == "__main__":
    main()