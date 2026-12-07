#!/usr/bin/env python3
"""Experimental two-PiDog cooperative homing v4.5, Raspberry Pi 5.
Run with --id A or B and --peer IP. Supervise in a cleared, level area.

Default behavior (unchanged): each dog rotates and scans for the other's pink
sticky note, and as soon as it sees it (stable detection) it sits down and
howls.

With --approach: sound first, then camera.
  1. If the camera sees nothing, the dog sends a UDP CALL; the peer barks; the
     sound direction sensor (dog.ears) gives a coarse bearing; the dog turns
     toward it and takes a short hop forward. It stands still while listening.
  2. After every hop the camera looks first. As soon as pink is stable, the
     camera takes over (center, step, repeat). If pink is lost, back to sound.
  3. It sits and howls only after the target is centered and near (pink area
     or ultrasonic) for RECOGNIZE_HOLD_SEC. The ultrasonic sensor also refuses
     forward steps closer than MIN_SAFE_DISTANCE_CM.
  --no-sound disables step 1 (camera scan only). If there is no reply or no
  sensor, it falls back to the camera scan.

The ultrasonic sensor and sound sensor cannot identify the peer, so they are
safety nets and hints, not guarantees. No guarantees of collision avoidance or
rendezvous. Run with --sound-test first to check the sound sensor's angles.
"""
import argparse
import json
import math
import random
import urllib.parse
import http.server
import socketserver
import socket
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
from vilib import Vilib
# Shared list that vilib's object detector refreshes in place (see objects_detection.py).
# That module needs tflite_runtime, so it is only required for --confirm-dog.
try:
    from vilib.objects_detection import object_detection_list_parameter
except ImportError as _exc:
    object_detection_list_parameter = None
    _OBJECT_DETECTION_ERROR = _exc
from pidog import Pidog
from unittest.mock import MagicMock

# Fake the Linux/hardware dependencies so robot_hat loads normally on Windows
mock_modules = [
    'smbus2',
    'lgpio',
    'pyaudio',
    'pygame',
    'gpiozero',
    'spidev',
    'RPi',
    'RPi.GPIO',
]

for mod in mock_modules:
    sys.modules[mod] = MagicMock()
    
PORT = 50555
HEARTBEAT_TIMEOUT = 3.0
MAX_STEPS = 150
MOVE_SPEED = 120  # Faster gait command; tune with --speed
HEAD_SPEED = 90
# Search speed. Three head angles (~62 deg camera FOV each) cover about +/-70 deg.
SCAN_YAW = 40
DETECT_MAX_FRAMES = 7         # frames sampled per look when a candidate is present
DETECT_MISS_BAIL = 2          # give up a look after this many consecutive empty frames
FRAME_GAP_SEC = 0.02
# Pink color thresholds, shared by calibration and detection so they cannot drift apart.
MIN_SAT = 65
MIN_VAL = 55
HUE_TOLERANCE = 13
# Apparent pink area is only a rough proxy for distance. Calibrate in a clear area.
TARGET_STOP_AREA = 0.055
TARGET_RESTART_AREA = 0.035  # hysteresis: stay "near" until area drops below this
# Ultrasonic range gating (head at yaw 0 so it faces the same way as the camera).
NEAR_DISTANCE_CM = 25.0       # centered pink + something this close = at the peer
MIN_SAFE_DISTANCE_CM = 15.0   # refuse forward steps closer than this
DISTANCE_SAMPLES = 3
# Recognition latch
RECOGNIZE_HOLD_SEC = 1.5      # near + centered must hold this long before sitting
RELEASE_AFTER_SEC = 8.0       # stand up and resume search if pink unseen this long while sitting
# Sound-then-camera approach (--approach). The sensor reports 0..359 degrees:
# front = 0, right = 90 (SunFounder docs). Left/back are not documented, so
# verify with --sound-test; adjust with --sound-offset / --sound-invert.
BARK_SOUND = "single_bark_1"  # played when the peer sends a CALL; check installed names
BARK_COOLDOWN_SEC = 0.8
SOUND_CALL_JITTER_SEC = 0.5   # random delay before calling so two dogs rarely call together
SOUND_LISTEN_SEC = 1.5        # how long to wait for the reply bark
SOUND_COLLECT_SEC = 0.25      # keep sampling this long after the first hit and average
SOUND_FRONT_OFFSET_DEG = 0.0  # raw angle that means "straight ahead"
SOUND_SIGN = -1               # raw angle grows clockwise; our bearing is + = left
SOUND_TURN_MIN_DEG = 15.0     # don't turn for smaller bearings
TURN_DEG_PER_STEP = 20.0      # rough body rotation per turn step; tune on your dog
SOUND_MAX_TURN_STEPS = 6
SOUND_HOP_STEPS = 2           # forward steps per sound hop
SOUND_MAX_MISSES = 2          # silent listens in a row before pausing sound
SOUND_PAUSE_CYCLES = 3        # search cycles to skip sound after that
SCAN_SETTLE_SEC = 0.1
LOST_TARGET_STEPS = 2
SEARCH_TURN_STEPS = 3  # Turn consistently instead of alternating tiny corrections
ALIGN_TURN_STEPS = 2
ALIGN_TOLERANCE = 0.12
TURN_CONFIRM_TOLERANCE = 0.24
MAX_ALIGN_TURNS = 12
HOWL_COOLDOWN_SEC = 15.0  # Avoid howling continuously during tracking


def sound_raw_to_bearing(raw, offset=SOUND_FRONT_OFFSET_DEG, sign=SOUND_SIGN):
    """Sensor angle (0..359, front = 0, right = 90) -> bearing in (-180, 180], + = left.

    Returns None for an invalid reading.
    """
    try:
        raw = float(raw)
    except (TypeError, ValueError):
        return None
    if not 0.0 <= raw <= 360.0:
        return None
    b = (sign * (raw - offset)) % 360.0
    return b - 360.0 if b > 180.0 else b


def sound_test(offset, invert, seconds=60):
    """Print raw and converted sound-sensor angles. Clap in front of, left of,
    right of and behind the dog, and check that the labels match."""
    sign = -SOUND_SIGN if invert else SOUND_SIGN
    dog = Pidog()
    print(f"Sound test for {seconds}s (offset={offset}, sign={sign:+d}). Clap at the front, "
          "left, right and back of the dog; Ctrl+C to stop.")
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end:
            if dog.ears.isdetected():
                raw = dog.ears.read()
                b = sound_raw_to_bearing(raw, offset, sign)
                if b is None:
                    print(f"raw={raw}: invalid")
                else:
                    label = ("front" if abs(b) < 45 else "left" if 45 <= b <= 135
                             else "right" if -135 <= b <= -45 else "back")
                    print(f"raw={raw} -> bearing {b:+.0f} deg ({label})")
                time.sleep(0.3)  # debounce one clap
            else:
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        dog.close()


# ---- IMU navigation (--nav) ------------------------------------------------
GYRO_DPS_PER_COUNT = 1.0 / 16.4  # gyroData is raw counts; 16.4 counts/dps assumes a +/-2000 dps range.
                                 # Verify with --imu-test (turn the dog 90 deg by hand) and tune --gyro-scale.
CM_PER_STEP = 6.0             # forward travel per gait step; MEASURE on your dog (--cm-per-step)
CAM_HALF_FOV_DEG = 30.0       # image error +/-1 maps to this many degrees (same as visual_scan)
REF_AREA = TARGET_STOP_AREA   # pink area seen at REF_RANGE_CM; range ~ REF_RANGE * sqrt(REF_AREA / area)
REF_RANGE_CM = NEAR_DISTANCE_CM
TURN_TOL_DEG = 12.0           # closed-loop turns stop within this heading error
MAX_TURN_MOVES = 14
GYRO_SETTLE_SEC = 0.15
BIN_DEG = 30                  # search coverage sectors
N_BINS = 360 // BIN_DEG
RANGE_SCAN_YAWS = (-60, -30, 0, 30, 60)
FREE_UNKNOWN_CM = 60.0        # assumed clearance when the ultrasonic gives no valid reading
HOP_STEPS_MAX = 6
SAFETY_MARGIN_CM = 10.0
ARRIVE_CM = 20.0
TARGET_MEMORY_SEC = 20.0      # keep a lost target's estimated position this long
TARGET_SMOOTH = 0.6           # weight of the newest target estimate
# Cooperative meeting (--meet): dogs share range estimates and close the distance together.
MEET_CM = NEAR_DISTANCE_CM + 5.0   # stop closing when the fused distance is about this
RANGE_FRESH_SEC = 3.0         # ignore range estimates older than this
MOVING_STATES = {"APPROACH", "GOTO_ESTIMATE", "SOUND_HOP"}  # peer states where it is walking toward us
# Peer identification (--identify): the seeker sends IDENT; the peer flashes its light bar
# a colour nothing else in the room is, and the seeker checks the camera for that colour
# near the pink note. A pink object that does not answer is not the peer.
IDENT_COLOR = "yellow"
IDENT_FLASH_SEC = 2.0
IDENT_MIN_PIXELS = 25         # extra yellow pixels needed near the note to count as the peer
IDENT_VALID_SEC = 20.0        # a confirmed peer stays confirmed this long
IGNORE_SEC = 30.0             # a rejected pink direction is skipped this long
IGNORE_DEG = 20.0
HOLD_MAX_SEC = 25.0           # stand still at most this long while the peer is homing in on me


def wrap180(a):
    """Angle in degrees -> (-180, 180]."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


class Navigator:
    """Dead-reckoned pose in a frame fixed at start-up (x forward, y left, cm; heading
    in degrees, + = left).

    Heading is the gyro yaw rate integrated over time. The PiDog IMU has no
    magnetometer, so it drifts (a few degrees per minute) and is only relative
    to the start pose. Position is step odometry (steps * cm_per_step), so it
    drifts too: re-observe the target often rather than trusting old estimates.
    """
    AXES = {"x": 0, "y": 1, "z": 2}

    def __init__(self, dog, axis="x", sign=1, scale=1.0, cm_per_step=CM_PER_STEP):
        self.dog = dog
        self.idx = self.AXES[axis]
        self.sign = 1 if sign >= 0 else -1
        self.scale = scale
        self.cm_per_step = cm_per_step
        self.bias = 0.0
        self.deadband = 0.5
        self.heading = 0.0
        self.x = 0.0
        self.y = 0.0
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

    def raw_rate(self):
        try:
            return float(self.dog.gyroData[self.idx]) * self.scale
        except Exception:
            return None

    def calibrate_bias(self, seconds=1.5, still_sd=2.0, max_tries=20):
        """Average the resting rate. Retries until the dog is actually still (noise below
        still_sd deg/s), so being handled during calibration cannot poison the bias."""
        for attempt in range(max_tries):
            vals = []
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                r = self.raw_rate()
                if r is not None:
                    vals.append(r)
                time.sleep(0.01)
            if not vals:
                print("WARNING: no gyro samples; heading will not update")
                return
            bias = sum(vals) / len(vals)
            sd = (sum((v - bias) ** 2 for v in vals) / len(vals)) ** 0.5
            if sd <= still_sd or attempt == max_tries - 1:
                break
            print(f"Gyro not still (noise {sd:.1f} deg/s); put the dog down and keep it still...")
        self.bias = bias
        self.deadband = max(0.3, 3.0 * sd)
        print(f"Gyro bias {self.bias:+.2f} deg/s, noise {sd:.2f}, deadband {self.deadband:.2f}")

    def start(self):
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.stop_event.set()

    def _loop(self):
        last = time.monotonic()
        while not self.stop_event.is_set():
            time.sleep(0.01)
            now = time.monotonic()
            dt = now - last
            last = now
            r = self.raw_rate()
            if r is None:
                continue
            rate = (r - self.bias) * self.sign
            if abs(rate) < self.deadband:
                continue
            with self.lock:
                self.heading = wrap180(self.heading + rate * dt)

    def advance(self, cm):
        with self.lock:
            h = math.radians(self.heading)
            self.x += cm * math.cos(h)
            self.y += cm * math.sin(h)


def make_markers(px=600):
    """Write printable ArUco markers marker_0.png (dog A) and marker_1.png (dog B)."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for mid in (0, 1):
        img = cv2.aruco.generateImageMarker(dictionary, mid, px)
        img = cv2.copyMakeBorder(img, px // 6, px // 6, px // 6, px // 6,
                                 cv2.BORDER_CONSTANT, value=255)  # white quiet zone
        cv2.imwrite(f"marker_{mid}.png", img)
        print(f"wrote marker_{mid}.png")


def imu_test(axis, sign, scale, seconds=60):
    """Print raw gyro rates and the integrated heading. Turn the dog LEFT by hand:
    the heading should increase. If it decreases, use --imu-sign -1. If nothing
    changes, try --imu-axis y or z (watch which raw value moves). If a 90 degree
    turn reads far from 90, adjust --gyro-scale."""
    dog = Pidog()
    nav = Navigator(dog, axis, sign, scale)
    print("Keep the dog still for gyro bias calibration...")
    nav.calibrate_bias()
    nav.start()
    print(f"IMU test for {seconds}s (axis={axis}, sign={nav.sign:+d}, scale={scale}). "
          "Rotate the dog by hand; Ctrl+C to stop.")
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end:
            gx, gy, gz = dog.gyroData
            print(f"gyro raw x={gx:8.1f} y={gy:8.1f} z={gz:8.1f} | heading {nav.heading:+7.1f} deg")
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        nav.stop()
        dog.close()


class CameraDetector:
    def __init__(self, color, robot_id, channel_order="bgr", confirm_dog=False,
                 marker_id=None, marker_cm=6.0, focal_px=554.0):
        self.channel_order = channel_order
        if confirm_dog and object_detection_list_parameter is None:
            raise RuntimeError(f"--confirm-dog needs vilib's object detection, which failed to "
                               f"import: {_OBJECT_DETECTION_ERROR!r}. Install tflite_runtime "
                               "(or ai-edge-litert) or run without --confirm-dog.")
        self.confirm_dog = confirm_dog
        self.marker_id = marker_id
        self.marker_cm = marker_cm
        self.focal_px = focal_px
        self.aruco = None
        if marker_id is not None:
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            self.aruco = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
            print(f"Marker mode: looking for ArUco id {marker_id} ({marker_cm:.1f} cm square, "
                  f"focal {focal_px:.0f} px); pink detection is off")
        self.pink_hue = None
        self.calibration_lock = threading.Lock()
        self.latest_bgr = None
        # vilib owns the camera (it opens Picamera2 internally), so nothing else
        # may open it. Vilib.img always holds the newest frame. We do not call
        # Vilib.display(): our own HTTP server below serves the annotated feed.
        Vilib.camera_start(vflip=False, hflip=False)
        if self.confirm_dog:
            Vilib.object_detect_switch(True)  # COCO model, includes the "dog" class
        deadline = time.monotonic() + 5.0
        while Vilib.img is None or not hasattr(Vilib.img, "shape"):
            if time.monotonic() > deadline:
                raise RuntimeError("vilib produced no camera frame within 5 s")
            time.sleep(0.05)
        time.sleep(1.0)
        self.color = "marker" if marker_id is not None else color
        self.robot_id = robot_id
        self.frame_lock = threading.Lock()
        self.latest_jpeg = None
        self.stable_target = False
        self.latest_status = {"state": "START", "head_yaw": 0, "stable": False}
        self.state_provider = lambda: ("START", 0)

    def to_bgr(self, frame):
        # Picamera2 RGB888 often delivers BGR-ordered numpy bytes on Pi.
        # --channel-order rgb can override this for alternate installations.
        return frame.copy() if self.channel_order == "bgr" else cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def calibrate_at(self, x, y):
        with self.frame_lock:
            frame = None if self.latest_bgr is None else self.latest_bgr.copy()
        if frame is None:
            raise ValueError("No camera frame available yet")
        h, w = frame.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Calibration point outside image")
        # Small patch avoids single-pixel noise. Click the middle of the pink note.
        patch = frame[max(0,y-7):min(h,y+8), max(0,x-7):min(w,x+8)]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        pixels = hsv.reshape(-1, 3)
        # Prefer colorful pixels over the white reflection on the note.
        # Same floors the detector uses, so a note that calibrates can also be detected.
        pixels = pixels[(pixels[:,1] >= MIN_SAT) & (pixels[:,2] >= MIN_VAL)]
        if len(pixels) < 10:
            raise ValueError(f"Patch is not saturated enough for detection (need S>={MIN_SAT}, "
                             f"V>={MIN_VAL}); click solid pink or improve the lighting")
        hue = int(np.median(pixels[:,0]))
        with self.calibration_lock:
            self.pink_hue = hue
        return {"hue": hue, "saturation": int(np.median(pixels[:,1])),
                "value": int(np.median(pixels[:,2]))}

    def snapshot(self):
        with self.frame_lock:
            return self.latest_jpeg

    def status(self):
        with self.frame_lock:
            return dict(self.latest_status)

    def publish(self, rgb, detection):
        # Only this camera-processing thread captures frames. HTTP clients
        # receive copies of the latest encoded image, never access Picamera2.
        state, yaw = self.state_provider()
        bgr = self.to_bgr(rgb)
        h, w = bgr.shape[:2]
        with self.frame_lock:
            self.latest_bgr = bgr.copy()
        cv2.line(bgr, (w // 2, 0), (w // 2, h), (200, 200, 200), 1)
        if detection:
            x, y, bw, bh = detection["bbox"]
            cv2.rectangle(bgr, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
            cv2.circle(bgr, (x + bw // 2, y + bh // 2), 5, (0, 255, 255), -1)
            cv2.putText(bgr, f"{self.color.upper()} err={detection['error']:+.3f} area={detection['area']:.4f}",
                        (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        else:
            cv2.putText(bgr, "No color candidate", (10, 64),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 255), 2)
        cv2.putText(bgr, "STABLE" if self.stable_target else "CANDIDATE / SEARCH",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 0) if self.stable_target else (220, 220, 220), 2)
        cv2.rectangle(bgr, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(bgr, f"PiDog {self.robot_id} | {state} | head {yaw:+d} deg",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        ok, encoded = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.frame_lock:
                self.latest_jpeg = encoded.tobytes()
                self.latest_status = {"state": state, "head_yaw": yaw,
                                      "target_color": self.color, "calibrated_hue": self.pink_hue,
                                      "channel_order": self.channel_order, "candidate": detection is not None,
                                      "detection": detection, "stable": self.stable_target}

    def dog_near(self, cx, cy, margin=0.05):
        """True if vilib's detector sees a 'dog' whose box contains (cx, cy) in pixels."""
        for obj in list(object_detection_list_parameter):
            if obj.get("class_name") != "dog":
                continue
            ymin, xmin, ymax, xmax = obj["bounding_box"]
            if (xmin - margin) * 640 <= cx <= (xmax + margin) * 640 and \
               (ymin - margin) * 480 <= cy <= (ymax + margin) * 480:
                return True
        return False

    def detect_marker(self, frame, bgr):
        """Find the peer's ArUco marker. The ID is the identity, so no other pattern can be
        mistaken for the peer. Range comes from the marker's apparent size (pinhole model):
        range = focal_px * marker_cm / side_px. Returns the same detection dict as the pink path."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.aruco.detectMarkers(gray)
        detection = None
        if ids is not None:
            for c, mid in zip(corners, ids.flatten()):
                if int(mid) != self.marker_id:
                    continue
                pts = c.reshape(4, 2)
                side = float(np.mean([np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]))
                if side < 6.0:
                    continue
                x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
                cx = float(pts[:, 0].mean())
                detection = {"error": round((cx - 320) / 320, 3),
                             "area": round(side * side / (640 * 480), 4),
                             "bbox": [x, y, w, h],
                             "range_cm": round(self.focal_px * self.marker_cm / side, 1),
                             "marker": True}
                break
        self.publish(frame, detection)
        return detection

    def detect(self):
        src = Vilib.img
        frame = None if src is None else src.copy()
        if frame is None:
            time.sleep(0.03)
            return None
        bgr = self.to_bgr(frame)
        if self.aruco is not None:
            return self.detect_marker(frame, bgr)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        with self.calibration_lock:
            center = self.pink_hue
        # Pink/magenta wraps around the OpenCV hue scale (0..179).
        # Default deliberately broad; clicking the sticky note calibrates
        # each camera's hue individually.
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        if center is None:
            hue_ranges = [(140, 179), (0, 8)]
        else:
            hue_ranges = [((center - HUE_TOLERANCE) % 180, (center + HUE_TOLERANCE) % 180)]
        for low, high in hue_ranges:
            spans = [(low, high)] if low <= high else [(0, high), (low, 179)]
            for lo, hi in spans:
                mask |= cv2.inRange(hsv, np.array((lo, MIN_SAT, MIN_VAL), dtype=np.uint8),
                                   np.array((hi, 255, 255), dtype=np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detection = None
        if contours:
            contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(contour)
            if area >= 250:
                x, y, w, h = cv2.boundingRect(contour)
                if w >= 10 and h >= 10:
                    cx = x + w / 2
                    detection = {"error": round((cx - 320) / 320, 3),
                                 "area": round(area / (640 * 480), 4),
                                 "bbox": [x, y, w, h]}
                    if self.confirm_dog:
                        detection["dog"] = self.dog_near(cx, y + h / 2)
        self.publish(frame, detection)
        return detection

    def close(self):
        Vilib.camera_close()

class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class CameraHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        detector = self.server.detector
        if self.path in ("/", "/index.html"):
            html = ("<!doctype html><html><head><meta name='viewport' "
                    "content='width=device-width, initial-scale=1'><title>PiDog Camera</title>"
                    "<style>body{background:#111;color:white;font-family:sans-serif;text-align:center}"
                    "img{max-width:98vw;height:auto;border:1px solid #555}</style></head>"
                    f"<body><h2>PiDog {detector.robot_id} camera</h2>"
                    "<img src='/video' alt='Live camera feed'>"
                    "<p>Yellow box: pink candidate. Click the center of the pink sticky note "
                    "to calibrate this camera's color threshold.</p>"
                    "<p id='result'>Calibration not yet selected</p>"
                    "<script>document.querySelector('img').addEventListener('click', async e => {"
                    "let r=e.target.getBoundingClientRect();"
                    "let x=Math.floor((e.clientX-r.left)*e.target.naturalWidth/r.width);"
                    "let y=Math.floor((e.clientY-r.top)*e.target.naturalHeight/r.height);"
                    "let t=document.getElementById('result');"
                    "try {let q=await fetch('/calibrate?x='+x+'&y='+y);"
                    "let j=await q.json();t.textContent=JSON.stringify(j);}"
                    "catch(err){t.textContent=String(err);}"
                    "});</script>"
                    "</body></html>").encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path.startswith('/calibrate?'):
            try:
                q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                result = detector.calibrate_at(int(q['x'][0]), int(q['y'][0]))
                body = json.dumps({"ok": True, **result}).encode()
                self.send_response(200)
            except (ValueError, KeyError, IndexError) as exc:
                body = json.dumps({"ok": False, "error": str(exc)}).encode()
                self.send_response(400)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == '/status':
            body = json.dumps(detector.status()).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == '/video':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            last_frame = None
            try:
                while not self.server.stop_event.is_set():
                    frame = detector.snapshot()
                    if frame is not None and frame is not last_frame:
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n')
                        self.wfile.write(f'Content-Length: {len(frame)}\r\n\r\n'.encode())
                        self.wfile.write(frame + b'\r\n')
                        self.wfile.flush()
                        last_frame = frame
                    time.sleep(0.12)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        else:
            self.send_error(404)

    def log_message(self, fmt, *args):
        # Suppress repetitive browser requests in the navigation logs.
        pass


def local_ip_toward(peer_ip):
    """This Pi's IP on the route to the peer (no packet is sent), or '?'."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect((peer_ip, 9))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "?"


class Robot:
    def __init__(self, robot_id, peer_ip, dry_run=False, move_speed=MOVE_SPEED, invert_turn=False,
                 web_port=8080, channel_order="bgr", udp_port=PORT, peer_port=None,
                 approach=False, use_sound=True, sound_offset=SOUND_FRONT_OFFSET_DEG,
                 sound_invert=False, confirm_dog=False, nav=False, imu_axis="x",
                 imu_sign=1, gyro_scale=1.0, cm_per_step=CM_PER_STEP, identify=False,
                 marker=False, marker_cm=6.0, focal_px=554.0, anchor=False):
        self.robot_id = robot_id
        self.approach = approach  # False: sit and howl on first sighting
        self.sound_enabled = bool(approach and use_sound)  # sound hops only in approach mode
        self.sound_offset = sound_offset
        self.sound_sign = -SOUND_SIGN if sound_invert else SOUND_SIGN
        self.listening = False          # True while waiting for the peer's bark
        self.last_bark_time = -BARK_COOLDOWN_SEC
        self.bark_lock = threading.Lock()
        self.sound_misses = 0
        self.sound_pause = 0
        self.peer_ip = peer_ip
        self.udp_port = udp_port
        self.peer_port = peer_port or udp_port
        self.role = "EXPLORER"  # Both robots search and approach
        self.target_color = "pink"  # Both PiDogs carry a pink sticky note
        self.led_color = "blue" if robot_id == "A" else "green"
        self.detection_history = deque(maxlen=5)
        self.min_target_area = 0.0008 if marker else 0.003
        self.dry_run = dry_run
        self.move_speed = move_speed
        self.invert_turn = invert_turn
        self.search_direction = "turn_left"
        self.align_direction = None
        self.align_turns = 0
        self.last_target_time = 0.0
        self.last_howl_time = -HOWL_COOLDOWN_SEC
        self.howl_lock = threading.Lock()
        self.recognition_lock = threading.Lock()
        self.recognized_peer = False
        self.near_since = None          # when the current near + centered hold began
        self.last_seen_sitting = 0.0    # last time pink was visible while latched
        self.stop_event = threading.Event()
        self.peer_last = 0.0
        self.peer_state = None
        self.state = "START"
        self.step_count = 0
        self.head_yaw = 0
        self.turn_bias = 1
        self.lost_target_steps = 0
        self.scan_reoriented = False
        self.nav = None            # Navigator when --nav is active
        self.deg_per_step = TURN_DEG_PER_STEP  # measured at start-up when --nav is active
        self.last_range = None     # (cm, time): my own latest range estimate to the peer
        self.peer_range = None     # (cm, time): the peer's latest range estimate to me
        self.ident_required = bool(identify) and not marker  # the marker ID already identifies the peer
        self.anchor = bool(anchor)  # hold position while searching; the peer does the exploring
        self.ident_ack = threading.Event()   # set when the peer reports its light bar is flashing
        self.peer_confirmed_until = 0.0
        self.ignore = None         # (world bearing, until): a pink direction found not to be the peer
        self.hold_until = 0.0      # stand still until this time (peer is identifying us)
        self._wait_logged = False  # printed the "no heartbeat" notice for the current outage
        self._last_status = 0.0
        self._hold_since = None    # when I started standing still for a homing peer
        self.flash_lock = threading.Lock()
        self.target_est = None     # {"x","y","time"} in the Navigator's frame
        self.covered = set()       # heading sectors already looked at from this spot
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", self.udp_port))
        self.sock.settimeout(0.2)
        self.dog = Pidog()
        if self.sound_enabled and not hasattr(self.dog, "ears"):
            print("WARNING: this PiDog library has no dog.ears; sound approach disabled "
                  "(camera scan only)")
            self.sound_enabled = False
        self.enable_lightbar()
        # Convention: dog A wears marker 0, dog B wears marker 1; each looks for the other's.
        self.camera = CameraDetector(self.target_color, self.robot_id, channel_order,
                                     confirm_dog=confirm_dog,
                                     marker_id=((1 if robot_id == "A" else 0) if marker else None),
                                     marker_cm=marker_cm, focal_px=focal_px)
        self.camera.state_provider = lambda: (self.state, self.head_yaw)
        self.web_server = ThreadedHTTPServer(("0.0.0.0", web_port), CameraHandler)
        self.web_server.detector = self.camera
        self.web_server.stop_event = self.stop_event
        self.web_thread = threading.Thread(target=self.web_server.serve_forever, daemon=True)
        self.web_thread.start()
        my_ip = local_ip_toward(self.peer_ip)
        print(f"PiDog {self.robot_id} is at {my_ip}; sending heartbeats to the peer at "
              f"{self.peer_ip}:{self.peer_port}, listening on UDP {self.udp_port}")
        print(f"Camera feed: http://{my_ip}:{web_port}/video (browser page at /)")
        self.dog.do_action("stand", speed=60)
        self.dog.wait_all_done()
        self.set_head(0, force=True)
        if nav:
            if hasattr(self.dog, "gyroData"):
                print("NAV: calibrating gyro bias; keep the dog still...")
                self.nav = Navigator(self.dog, imu_axis, imu_sign, gyro_scale, cm_per_step)
                self.nav.calibrate_bias()
                self.nav.start()
                if not self.dry_run:
                    self.calibrate_turn()
                print(f"Mode: NAV (IMU heading, {cm_per_step:.1f} cm/step odometry, sector search)")
            else:
                print("WARNING: this PiDog library has no dog.gyroData; --nav disabled")
        if self.approach:
            how = "sound hops then camera" if self.sound_enabled else "camera scan only"
            print(f"Mode: APPROACH ({how}; gait speed={self.move_speed}); near<={NEAR_DISTANCE_CM:.0f} cm, "
                  f"min safe step distance={MIN_SAFE_DISTANCE_CM:.0f} cm; no collision guarantee")
        else:
            print(f"Mode: SIT-ON-SIGHT (gait speed={self.move_speed}); sits and howls when it sees the peer")

    def enable_lightbar(self):
        """Set each robot's identifying color using the PiDog RGB strip API."""
        try:
            self.dog.rgb_strip.set_mode("monochromatic", self.led_color, 1)
            print(f"PiDog {self.robot_id}: light bar set to {self.led_color}")
        except Exception as exc:
            print(f"WARNING: light bar initialization failed: {exc!r}")
            print("Inspect dir(dog.rgb_strip) and verify the installed PiDog API.")

    def set_head(self, yaw, force=False):
        """Point the camera; positive yaw follows the PiDog head API convention.

        Skips the servo move and settle delay when the head is already there
        (pass force=True after anything that may have moved it, like a sit/stand).
        """
        if self.stop_event.is_set() or self.recognized_peer:
            return False
        yaw = max(-60, min(60, yaw))
        self.detection_history.clear()
        self.camera.stable_target = False
        if yaw == self.head_yaw and not force:
            return True
        if self.dry_run:
            print(f"DRY RUN head yaw: {yaw}")
        else:
            self.dog.head_move([[yaw, 0, 0]], immediately=True, speed=HEAD_SPEED)
            self.dog.wait_head_done()
        self.head_yaw = yaw
        time.sleep(SCAN_SETTLE_SEC)  # Allow camera image to settle
        return True

    def stable_detection(self, detection):
        """Require five consecutive similar target locations before acting."""
        if detection is None or detection["area"] < self.min_target_area:
            self.camera.stable_target = False
            self.detection_history.clear()
            return None
        self.detection_history.append(detection)
        if len(self.detection_history) < self.detection_history.maxlen:
            return None
        errors = [d["error"] for d in self.detection_history]
        if max(errors) - min(errors) > 0.25:
            self.camera.stable_target = False
            return None
        self.camera.stable_target = True
        return {
            "error": sum(errors) / len(errors),
            "area": sum(d["area"] for d in self.detection_history) / len(errors),
            "bbox": self.detection_history[-1]["bbox"],
            # marker mode: mean metric range over the window (None for pink detections)
            "range_cm": (sum(r) / len(r) if (r := [d["range_cm"] for d in self.detection_history
                                                  if "range_cm" in d]) else None),
            # vilib object detector agrees (a "dog" box around the pink note) in 3+ of 5 frames
            "dog": sum(1 for d in self.detection_history if d.get("dog")) >= 3,
        }

    def detect_stable(self):
        """Sample consecutive frames without moving; reset after any body turn.

        Gives up after DETECT_MISS_BAIL consecutive empty frames, so an empty
        view costs ~2 frames instead of a full 7-frame window. In the default
        (sit-on-sight) mode, the first stable sighting latches recognition.
        """
        misses = 0
        for _ in range(DETECT_MAX_FRAMES):
            if self.stop_event.is_set() or not self.peer_ok():
                return None
            detection = self.camera.detect()
            if detection is None:
                misses += 1
                if misses >= DETECT_MISS_BAIL:
                    self.camera.stable_target = False
                    self.detection_history.clear()
                    return None
            else:
                misses = 0
                print("Target candidate:", detection)
            stable = self.stable_detection(detection)
            if stable is not None:
                print("Stable target:", stable)
                if not self.approach:
                    self.sit_and_howl_on_recognition()
                return stable
            time.sleep(FRAME_GAP_SEC)
        return None

    def read_distance(self):
        """Median of a few ultrasonic samples in cm, or None if unavailable.

        Call only while standing still: readings are noisy during a gait.
        Returns None in dry-run or when the sensor gives no valid reading, in
        which case callers fall back to camera-only behavior.
        """
        if self.dry_run:
            return None
        vals = []
        for _ in range(DISTANCE_SAMPLES):
            try:
                d = self.dog.read_distance()
            except Exception:
                d = -1
            if d is not None and 2.0 <= d <= 400.0:
                vals.append(d)
            time.sleep(0.03)
        if not vals:
            return None
        vals.sort()
        return vals[len(vals) // 2]

    # ---- Sound-then-camera approach (--approach) -------------------------

    def on_call(self):
        """The peer sent a CALL: bark once so it can find us by sound.

        Runs on the receiver thread. We stay silent while we are listening
        ourselves, otherwise our own bark would trigger our own sensor.
        """
        if self.listening:
            return
        now = time.monotonic()
        with self.bark_lock:
            if now - self.last_bark_time < BARK_COOLDOWN_SEC:
                return
            self.last_bark_time = now
        print(f"PiDog {self.robot_id}: peer called; barking")
        if self.dry_run:
            return

        def play():
            try:
                self.dog.speak(BARK_SOUND)
            except Exception as exc:
                print(f"Bark playback failed: {exc!r}. Check dog.speak() and installed sound names.")
        threading.Thread(target=play, daemon=True).start()

    def read_sound_bearing(self):
        """One sensor poll: bearing in degrees (+ = left), or None if no sound."""
        try:
            if not self.dog.ears.isdetected():
                return None
            return sound_raw_to_bearing(self.dog.ears.read(), self.sound_offset, self.sound_sign)
        except Exception as exc:
            print(f"Sound sensor read failed: {exc!r}")
            return None

    def listen_for_peer(self):
        """Ask the peer to bark and return the reply's bearing (deg, + = left) or None.

        Call only while standing still with the head centered: servo and gait
        noise would swamp the sensor.
        """
        if self.dry_run:
            print("DRY RUN: sound listen")
            return None
        # Short random delay so two dogs rarely call at the same moment (a dog
        # that is listening does not bark, so simultaneous calls cancel out).
        self.stop_event.wait(random.uniform(0.0, SOUND_CALL_JITTER_SEC))
        self.read_sound_bearing()  # clear any stale trigger
        samples = []
        first = None
        self.listening = True
        try:
            self.send("CALL")
            start = time.monotonic()
            while not self.stop_event.is_set():
                now = time.monotonic()
                if now - start > SOUND_LISTEN_SEC:
                    break
                b = self.read_sound_bearing()
                if b is not None:
                    samples.append(b)
                    if first is None:
                        first = now
                if first is not None and now - first >= SOUND_COLLECT_SEC:
                    break
                time.sleep(0.02)
        finally:
            self.listening = False
        if not samples:
            return None
        # Circular mean, so bearings either side of +/-180 average correctly.
        s = sum(math.sin(math.radians(b)) for b in samples)
        c = sum(math.cos(math.radians(b)) for b in samples)
        return math.degrees(math.atan2(s, c))

    def sound_seek(self):
        """One sound hop: call, listen, turn toward the bearing, step forward.

        Returns True if sound steered the dog (the caller should let the camera
        look next), or False if sound gave nothing (the caller should fall back
        to the visual scan).
        """
        if self.sound_pause > 0:
            self.sound_pause -= 1
            return False
        self.state = "SOUND_SEEK"
        self.set_head(0)
        bearing = self.listen_for_peer()
        if self.stop_event.is_set():
            return True
        if bearing is None:
            self.sound_misses += 1
            print(f"No reply to sound call ({self.sound_misses}/{SOUND_MAX_MISSES})")
            if self.sound_misses >= SOUND_MAX_MISSES:
                self.sound_misses = 0
                self.sound_pause = SOUND_PAUSE_CYCLES
            return False
        self.sound_misses = 0
        print(f"Peer heard at bearing {bearing:+.0f} deg ({'left' if bearing > 0 else 'right'})")
        if abs(bearing) >= SOUND_TURN_MIN_DEG:
            if self.nav:
                self.turn_to(self.nav.heading + bearing)
            else:
                steps = max(1, min(SOUND_MAX_TURN_STEPS, round(abs(bearing) / TURN_DEG_PER_STEP)))
                self.move("turn_left" if bearing > 0 else "turn_right", steps=steps)
            # If the turn put the pink target in view, let the camera take over
            # instead of walking blind.
            if self.detect_stable() is not None:
                return True
        self.state = "SOUND_HOP"
        self.move("forward", steps=SOUND_HOP_STEPS, distance=self.read_distance())
        self.step_count += 1
        return True

    def near_enough(self, area, distance, range_cm=None):
        """Near = big pink blob (or marker closer than MEET_CM), or something close ahead of a
        centered target."""
        if range_cm is not None:
            return range_cm <= MEET_CM or (distance is not None and distance <= NEAR_DISTANCE_CM)
        return area >= TARGET_STOP_AREA or (distance is not None and distance <= NEAR_DISTANCE_CM)

    def sit_and_howl_on_recognition(self):
        """Latch recognition: sit once, howl, and stay seated until release_recognition()."""
        with self.recognition_lock:
            if self.recognized_peer:
                return
            self.recognized_peer = True
            self.state = "RECOGNIZED_SITTING"
            self.near_since = None
            self.last_seen_sitting = time.monotonic()

        print(f"PiDog {self.robot_id}: peer recognized; sitting down and howling!")
        # This is called by the navigation thread, so gait commands are serialized.
        if not self.dry_run:
            try:
                self.dog.wait_all_done()
                self.dog.do_action("sit", speed=60)
                self.dog.wait_all_done()
            except Exception as exc:
                print(f"Sit action failed: {exc!r}")
        else:
            print("DRY RUN: sit")
        self.howl_on_sighting()

    def release_recognition(self):
        """Undo the latch (e.g. after a false positive): stand up and resume searching."""
        with self.recognition_lock:
            if not self.recognized_peer:
                return
            self.recognized_peer = False
        print(f"PiDog {self.robot_id}: pink not seen for {RELEASE_AFTER_SEC:.0f}s while sitting; "
              "standing up and resuming search")
        self.state = "SEARCH"
        self.near_since = None
        self.align_direction = None
        self.align_turns = 0
        self.detection_history.clear()
        if not self.dry_run:
            try:
                self.dog.do_action("stand", speed=60)
                self.dog.wait_all_done()
            except Exception as exc:
                print(f"Stand action failed: {exc!r}")
        else:
            print("DRY RUN: stand")
        self.set_head(0, force=True)

    def howl_on_sighting(self):
        """Howl after a stable pink detection, at most once per cooldown.

        Sound runs in a daemon thread so camera tracking is not blocked.
        PiDog's built-in sound name is 'howling' on supported versions.
        """
        now = time.monotonic()
        with self.howl_lock:
            if now - self.last_howl_time < HOWL_COOLDOWN_SEC:
                return
            self.last_howl_time = now
        print(f"PiDog {self.robot_id}: stable pink target seen; HOWL!")
        if self.dry_run:
            return

        def play():
            try:
                self.dog.speak("howling")
            except Exception as exc:
                print(f"Howl playback failed: {exc!r}. Check dog.speak() and installed sound names.")
        threading.Thread(target=play, daemon=True).start()

    def peer_is_homing(self):
        """True while the peer reports it has found me (tracking, approaching or walking to
        my position), so I should hold still instead of wandering off."""
        return self.peer_ok() and self.peer_state in (
            "TRACK_CAMERA", "APPROACH", "GOTO_ESTIMATE", "VISUAL_NEAR_TARGET", "IDENTIFY")

    def status_line(self):
        """One line every 5 s so a stopped dog's log shows what it was doing and why."""
        now = time.monotonic()
        if now - self._last_status < 5.0:
            return
        self._last_status = now
        pose = (f"x={self.nav.x:.0f} y={self.nav.y:.0f} cm, heading {self.nav.heading:+.0f}"
                if self.nav else "no nav")
        lr = self.last_range
        rng = f"{lr[0]:.0f} cm ({now - lr[1]:.0f}s ago)" if lr else "none"
        print(f"[status] {self.state} | {pose} | my range {rng} | peer state {self.peer_state}")

    def peer_ok(self):
        return time.monotonic() - self.peer_last < HEARTBEAT_TIMEOUT

    def send(self, typ="STATUS", **extra):
        msg = {"type": typ, "robot_id": self.robot_id, "state": self.state, **extra}
        try:
            self.sock.sendto(json.dumps(msg).encode(), (self.peer_ip, self.peer_port))
        except OSError:
            pass

    def receiver(self):
        while not self.stop_event.is_set():
            try:
                data, addr = self.sock.recvfrom(4096)
                if addr[0] != self.peer_ip:
                    continue
                msg = json.loads(data)
                if msg.get("robot_id") == self.robot_id:
                    continue
                if msg.get("type") == "STATUS":
                    self.peer_last = time.monotonic()
                    self.peer_state = msg.get("state")
                    rc = msg.get("range_cm")
                    if isinstance(rc, (int, float)) and rc > 0:
                        self.peer_range = (float(rc), time.monotonic())
                elif msg.get("type") == "CALL":
                    self.on_call()
                elif msg.get("type") == "IDENT":
                    self.on_identify()
                elif msg.get("type") == "IDENT_ACK":
                    self.ident_ack.set()
                elif msg.get("type") == "STOP":
                    self.stop_event.set()
            except socket.timeout:
                pass
            except (ValueError, OSError):
                if not self.stop_event.is_set():
                    time.sleep(0.05)

    def heartbeat(self):
        while not self.stop_event.is_set():
            lr = self.last_range
            fresh = lr is not None and time.monotonic() - lr[1] < RANGE_FRESH_SEC
            self.send(range_cm=round(lr[0], 1) if fresh else None)
            self.stop_event.wait(0.2)

    def move(self, action, steps=1, distance=None):
        """Execute a bounded action. Forward steps are refused when something is
        closer than MIN_SAFE_DISTANCE_CM (pass `distance` to reuse a fresh reading)."""
        if self.stop_event.is_set() or self.recognized_peer or not self.peer_ok():
            return False
        while time.monotonic() < self.hold_until and not self.stop_event.is_set():
            time.sleep(0.05)  # the peer is identifying us: stay still while its light bar flashes
        if action == "forward":
            d = distance if distance is not None else self.read_distance()
            if d is not None and d < MIN_SAFE_DISTANCE_CM:
                print(f"Forward step refused: obstacle at {d:.0f} cm (< {MIN_SAFE_DISTANCE_CM:.0f} cm)")
                return False
        if action.startswith("turn"):
            self.detection_history.clear()
            if self.invert_turn:
                action = "turn_right" if action == "turn_left" else "turn_left"
        if self.dry_run:
            print("DRY RUN:", action, "steps:", steps)
            if action == "forward" and self.nav:
                self.nav.advance(steps * self.nav.cm_per_step)
            time.sleep(0.2)
            return True
        self.dog.do_action(action, step_count=steps, speed=self.move_speed)
        self.dog.wait_all_done()
        if action == "forward" and self.nav:
            self.nav.advance(steps * self.nav.cm_per_step)
            print(f"Pose: x={self.nav.x:.0f} y={self.nav.y:.0f} cm, heading {self.nav.heading:+.0f} deg")
        return not self.stop_event.is_set()

    # ---- IMU navigation (--nav) ------------------------------------------

    def calibrate_turn(self, steps=3):
        """Turn left a few steps at start-up and read the IMU. This fixes the gyro sign
        (so a physical left turn raises the heading) and measures degrees per turn step.
        Needs about half a metre of clear floor; the dog ends up rotated by ~60 deg."""
        print(f"NAV: turn calibration ({steps} left steps); keep the area clear...")
        h0 = self.nav.heading
        action = "turn_right" if self.invert_turn else "turn_left"  # physical left
        try:
            self.dog.do_action(action, step_count=steps, speed=self.move_speed)
            self.dog.wait_all_done()
        except Exception as exc:
            print(f"Turn calibration failed: {exc!r}")
            return
        time.sleep(GYRO_SETTLE_SEC * 2)
        delta = wrap180(self.nav.heading - h0)
        if abs(delta) < 8.0:
            print(f"WARNING: IMU saw only {delta:+.1f} deg for {steps} turn steps; check "
                  "--imu-axis / --gyro-scale. Keeping defaults.")
            return
        if delta < 0:
            self.nav.sign = -self.nav.sign
            with self.nav.lock:
                self.nav.heading = wrap180(h0 - delta)
            delta = -delta
            print(f"NAV: gyro sign flipped (imu-sign now {self.nav.sign:+d})")
        raw = delta / steps
        self.deg_per_step = min(30.0, max(8.0, raw))
        note = "" if raw == self.deg_per_step else f" (clamped from {raw:.1f})"
        print(f"NAV: left turn read {delta:.0f} deg for {steps} steps -> {self.deg_per_step:.1f} deg/step{note}")

    def turn_to(self, target_heading, tol=TURN_TOL_DEG, max_moves=MAX_TURN_MOVES):
        """Closed-loop turn: rotate in small steps until the IMU heading is within tol.
        Gives up early if the heading keeps moving away from the target."""
        if not self.nav:
            return False
        if self.dry_run:
            print(f"DRY RUN: turn_to {target_heading:+.0f}")
            return True
        self.set_head(0)
        prev, worse = None, 0
        for _ in range(max_moves):
            err = wrap180(target_heading - self.nav.heading)
            if abs(err) <= tol:
                return True
            if prev is not None and abs(err) > abs(prev) + 8.0:
                worse += 1
                if worse >= 3:
                    print("turn_to: heading is moving away from the target; the IMU sign, "
                          "--imu-axis or --invert-turn is probably wrong")
                    return False
            else:
                worse = 0
            prev = err
            # Turn steps can be small (6-9 deg), so use bursts of 4 for big errors and a
            # single step near the target so a mis-measured step size cannot overshoot.
            if abs(err) > 3 * self.deg_per_step:
                steps = 4
            elif abs(err) < 1.5 * self.deg_per_step:
                steps = 1
            else:
                steps = 2
            if not self.move("turn_left" if err > 0 else "turn_right", steps=steps):
                return False
            time.sleep(GYRO_SETTLE_SEC)
        print(f"turn_to: gave up; heading error {wrap180(target_heading - self.nav.heading):+.0f} deg")
        return False

    def estimate_range(self, area, distance=None, range_cm=None):
        """Range to the peer in cm. Pink area gives a rough estimate (area ~ 1/range^2,
        calibrated by REF_AREA at REF_RANGE_CM); a centered ultrasonic reading replaces
        it only when the two roughly agree, so a wall in the way is not mistaken for the peer."""
        if range_cm is not None:
            return range_cm  # metric range from the ArUco marker beats the pink-area guess
        if area is None or area <= 0:
            return distance
        r_area =REF_RANGE_CM * math.sqrt(REF_AREA / area)
        if distance is not None and 0.6 * r_area <= distance <= 1.6 * r_area:
            return distance
        return r_area

    def remember_target(self, rel_bearing_deg, area, distance=None, range_cm=None):
        """Convert a sighting (bearing relative to the body, size, optional ultrasonic)
        into a target position in the Navigator frame, so it survives losing sight of it."""
        if not self.nav:
            return
        rng = self.estimate_range(area, distance, range_cm)
        if rng is None:
            return
        self.last_range = (rng, time.monotonic())
        world =self.nav.heading + rel_bearing_deg
        tx = self.nav.x + rng * math.cos(math.radians(world))
        ty = self.nav.y + rng * math.sin(math.radians(world))
        now = time.monotonic()
        old = self.target_est
        if old is not None and now - old["time"] < TARGET_MEMORY_SEC:
            tx = TARGET_SMOOTH * tx + (1 - TARGET_SMOOTH) * old["x"]
            ty = TARGET_SMOOTH * ty + (1 - TARGET_SMOOTH) * old["y"]
        self.target_est = {"x": tx, "y": ty, "time": now}
        print(f"Target estimate: range {rng:.0f} cm, world bearing {world:+.0f} deg "
              f"-> ({tx:.0f}, {ty:.0f}) cm")

    def range_scan(self):
        """Ultrasonic distance at several head angles, as [(angle relative to body, cm or None)]."""
        out = []
        for rel in RANGE_SCAN_YAWS:
            if self.stop_event.is_set():
                break
            self.set_head(rel)
            out.append((rel, self.read_distance()))
        self.set_head(0)
        return out

    def pick_detour(self, goal_world):
        """Free-space heading choice: among directions with enough clearance, prefer
        long clearance and a small angle to the goal. Returns (world heading, clearance cm)
        or (None, None) if everything is blocked."""
        best, best_clear, best_score = None, None, None
        for rel, d in self.range_scan():
            clear = d if d is not None else FREE_UNKNOWN_CM
            if clear < MIN_SAFE_DISTANCE_CM + 10:
                continue
            world = self.nav.heading + rel
            score = min(clear, 100.0) - 0.5 * abs(wrap180(world - goal_world))
            if best_score is None or score > best_score:
                best, best_clear, best_score = world, clear, score
        return best, best_clear

    def mark_covered(self):
        """Record the sectors the camera has just looked at (head at 0 and +/-SCAN_YAW)."""
        h = self.nav.heading
        for yaw in (0, SCAN_YAW, -SCAN_YAW):
            for b in range(N_BINS):
                center = b * BIN_DEG + BIN_DEG / 2
                if abs(wrap180(center - (h + yaw))) <= CAM_HALF_FOV_DEG:
                    self.covered.add(b)

    def next_search_heading(self):
        """Body heading for the next look: the nearest unsearched sector in the search
        direction, placed at the edge of the head sweep so each stop covers new ground.
        None when the full circle has been covered."""
        h = self.nav.heading
        direction = 1 if self.search_direction == "turn_left" else -1
        best_ahead, best_center = None, None
        for b in range(N_BINS):
            if b in self.covered:
                continue
            center = b * BIN_DEG + BIN_DEG / 2
            ahead = (direction * (center - h)) % 360.0
            if best_ahead is None or ahead < best_ahead:
                best_ahead, best_center = ahead, center
        if best_center is None:
            return None
        lead = SCAN_YAW + CAM_HALF_FOV_DEG - BIN_DEG / 2
        return best_center + direction * lead

    def systematic_search(self):
        """Replace blind rotation: sweep, mark sectors covered, turn straight to the next
        unsearched sector, and relocate once the full circle is clear."""
        self.state = "SEARCH_SYSTEMATIC"
        det = self.visual_scan(skip_center=True)
        if self.recognized_peer:
            return
        if det is not None:
            self.track(det)
            return
        if self.scan_reoriented:
            self.scan_reoriented = False
            print("Reoriented toward target; reacquiring camera")
            return
        self.mark_covered()
        if self.peer_is_homing():
            # The peer has found me and is walking over. My marker is a flat sign, so turning
            # my body would face it away from the peer: stand still (head scans still run).
            now = time.monotonic()
            if self._hold_since is None:
                self._hold_since = now
            if now - self._hold_since < HOLD_MAX_SEC:
                self.state = "HOLD_FOR_PEER"
                self.covered.clear()
                self.stop_event.wait(0.3)
                return
        else:
            self._hold_since = None
        nxt = self.next_search_heading()
        if nxt is None:
            if self.anchor:
                # Anchor: never wander, only sweep in place so the other dog can find me.
                print("Holding position and sweeping again (anchor mode)")
                self.covered.clear()
                return
            print("Full circle clear from here; relocating")
            self.relocate()
            return
        print(f"Search: {len(self.covered)}/{N_BINS} sectors covered; turning to {wrap180(nxt):+.0f} deg")
        self.turn_to(nxt)
        self.step_count += 1

    def relocate(self):
        """Nothing in view from this spot: range-scan, turn toward the clearest direction,
        take a hop, and start a fresh coverage map."""
        self.state = "RELOCATE"
        world, clear = self.pick_detour(self.nav.heading)
        self.covered.clear()
        if world is None:
            print("Relocate: boxed in; turning around")
            self.turn_to(self.nav.heading + 180.0)
            return
        self.turn_to(world)
        steps = max(1, min(HOP_STEPS_MAX, int((min(clear, 100.0) - SAFETY_MARGIN_CM) / self.nav.cm_per_step)))
        print(f"Relocate: heading {wrap180(world):+.0f} deg, clearance {clear:.0f} cm, {steps} steps")
        self.move("forward", steps=steps)
        self.step_count += 1

    # ---- Peer identification (--identify) ---------------------------------

    def peer_confirmed(self):
        return time.monotonic() < self.peer_confirmed_until

    def grab_frame(self):
        """Fresh BGR frame (without overlays) or None."""
        self.camera.detect()
        with self.camera.frame_lock:
            return None if self.camera.latest_bgr is None else self.camera.latest_bgr.copy()

    @staticmethod
    def led_score(bgr, bbox):
        """Bright yellow pixels in a generous region around the pink note (the peer's light
        bar sits on its body, not on the note itself)."""
        x, y, w, h = bbox
        cx, cy = x + w // 2, y + h // 2
        hw, hh = int(2.5 * w) + 40, int(3 * h) + 40
        x0, x1 = max(0, cx - hw), min(bgr.shape[1], cx + hw)
        y0, y1 = max(0, cy - hh), min(bgr.shape[0], cy + hh)
        roi = bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return 0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array((18, 110, 170), np.uint8), np.array((38, 255, 255), np.uint8))
        return int(cv2.countNonZero(mask))

    def on_identify(self):
        """The peer asked us to prove who we are: flash the light bar yellow for a moment
        and stand still so it can look at us. Runs on the receiver thread."""
        if self.dry_run or not self.flash_lock.acquire(blocking=False):
            return
        self.hold_until = time.monotonic() + IDENT_FLASH_SEC + 0.5

        def run():
            try:
                try:
                    self.dog.rgb_strip.set_mode("monochromatic", IDENT_COLOR, 1)
                except Exception as exc:
                    print(f"Identify flash failed ({exc!r}); is {IDENT_COLOR!r} a valid rgb_strip colour?")
                self.send("IDENT_ACK")
                print(f"PiDog {self.robot_id}: identifying to peer (light bar {IDENT_COLOR})")
                time.sleep(IDENT_FLASH_SEC)
                try:
                    self.dog.rgb_strip.set_mode("monochromatic", self.led_color, 1)
                except Exception:
                    pass
            finally:
                self.flash_lock.release()
        threading.Thread(target=run, daemon=True).start()

    def identify_peer(self, bbox):
        """Ask the peer to flash its light bar and check that the camera sees it next to the
        pink note. True only if the extra yellow appears; a plain pink object never answers."""
        if bbox is None:
            return False
        if self.dry_run:
            print("DRY RUN: identify handshake")
            return True
        self.state = "IDENTIFY"
        self.set_head(0)
        base = []
        for _ in range(3):
            f = self.grab_frame()
            if f is not None:
                base.append(self.led_score(f, bbox))
            time.sleep(0.1)
        if not base:
            return False
        baseline = max(base)
        self.ident_ack.clear()
        self.send("IDENT")
        if not self.ident_ack.wait(1.0):
            print("Identify: no answer from the peer (is it running --identify/--meet?)")
            return False
        time.sleep(0.25)
        best = 0
        for _ in range(6):
            f = self.grab_frame()
            if f is not None:
                best = max(best, self.led_score(f, bbox))
            time.sleep(0.12)
        gain = best - baseline
        ok = gain >= IDENT_MIN_PIXELS
        print(f"Identify: yellow pixels baseline {baseline}, during flash {best} (+{gain}) -> "
              + ("PEER CONFIRMED" if ok else "not the peer"))
        if ok:
            self.peer_confirmed_until = time.monotonic() + IDENT_VALID_SEC
            self.ignore = None
        return ok

    def mark_ignored(self, error, yaw=0):
        """Remember a pink direction that failed identification so search stops returning to it."""
        if not self.nav:
            return
        world = self.nav.heading + yaw - error * CAM_HALF_FOV_DEG
        self.ignore = (world, time.monotonic() + IGNORE_SEC)
        self.target_est = None
        print(f"Ignoring pink at world bearing {wrap180(world):+.0f} deg for {IGNORE_SEC:.0f} s (not the peer)")

    def is_ignored(self, error, yaw=0):
        if not self.nav or self.ignore is None:
            return False
        world, until = self.ignore
        if time.monotonic() > until:
            self.ignore = None
            return False
        here = self.nav.heading + yaw - error * CAM_HALF_FOV_DEG
        return abs(wrap180(here - world)) < IGNORE_DEG

    def fused_range(self):
        """Distance to the peer in cm, averaging my estimate with the peer's estimate of its
        distance to me (two independent camera/ultrasonic readings). None if neither is fresh."""
        now = time.monotonic()
        mine = self.last_range[0] if self.last_range and now - self.last_range[1] < RANGE_FRESH_SEC else None
        theirs = self.peer_range[0] if self.peer_range and now - self.peer_range[1] < RANGE_FRESH_SEC else None
        vals = [v for v in (mine, theirs) if v is not None]
        if not vals:
            return None
        fused = sum(vals) / len(vals)
        print(f"Distance to peer: mine={mine if mine is None else round(mine)} cm, "
              f"peer's={theirs if theirs is None else round(theirs)} cm -> {fused:.0f} cm")
        return fused

    def closing_hop_steps(self, dist_cm):
        """Forward steps to close the gap to MEET_CM. If the peer is walking toward us too,
        each dog covers half the gap, so they meet instead of overshooting."""
        gap = dist_cm - MEET_CM
        if self.peer_state in MOVING_STATES:
            gap /= 2.0
        return max(1, min(HOP_STEPS_MAX, int(gap / self.nav.cm_per_step)))

    def go_toward_estimate(self):
        """Walk toward the remembered target position when it is out of sight: turn to the
        bearing with the IMU, check clearance, detour if blocked, hop, let the camera look.
        Returns True if it acted, False if there is no usable estimate."""
        t = self.target_est
        if t is None:
            return False
        if time.monotonic() - t["time"] > TARGET_MEMORY_SEC:
            self.target_est = None
            return False
        dx, dy = t["x"] - self.nav.x, t["y"] - self.nav.y
        dist = math.hypot(dx, dy)
        if dist < max(ARRIVE_CM, MEET_CM):
            print("At the estimated target position but no pink in view; dropping the estimate")
            self.target_est = None
            return False
        self.state = "GOTO_ESTIMATE"
        bearing = math.degrees(math.atan2(dy, dx))
        self.turn_to(bearing)
        free = self.read_distance()
        if free is not None and free < MIN_SAFE_DISTANCE_CM + 5:
            world, clear = self.pick_detour(bearing)
            if world is None:
                print("Path to estimate blocked on all sides; dropping the estimate")
                self.target_est = None
                return False
            self.turn_to(world)
            free = clear
        fused = self.fused_range()
        if fused is not None:
            dist = fused  # trust the two-dog average over my dead-reckoned estimate
        reach = dist if free is None else min(dist, free - SAFETY_MARGIN_CM)
        steps = self.closing_hop_steps(reach)  # stops MEET_CM short of the target, never on top of it
        print(f"Going to estimate: {dist:.0f} cm away, bearing {wrap180(bearing):+.0f} deg, {steps} steps")
        self.covered.clear()
        self.move("forward", steps=steps, distance=free)
        self.step_count += 1
        return True

    def turn_toward(self, direction, steps=ALIGN_TURN_STEPS):
        """Turn in one direction and reacquire; never reverse on a single noisy frame."""
        self.align_direction = direction
        self.align_turns += steps
        self.search_direction = direction
        print(f"Aligning: {direction}, {steps} steps (total {self.align_turns})")
        self.set_head(0)
        return self.move(direction, steps=steps)

    def visual_scan(self, skip_center=False):
        """Sweep the head, then commit to rotating toward an off-axis sighting.

        skip_center=True when the caller just looked straight ahead and saw
        nothing, so the center is not sampled twice.
        """
        self.scan_reoriented = False
        # Scan the side we're already rotating toward first.
        if self.search_direction == "turn_left":
            angles = [0, SCAN_YAW, -SCAN_YAW]
        else:
            angles = [0, -SCAN_YAW, SCAN_YAW]
        if skip_center:
            angles.remove(0)
        for yaw in angles:
            if self.stop_event.is_set() or not self.peer_ok():
                return None
            self.set_head(yaw)
            seen = self.detect_stable()
            if self.recognized_peer:
                return None  # sit-on-sight latched during this look
            if seen is None:
                continue
            if self.is_ignored(seen["error"], yaw):
                continue
            self.last_target_time = time.monotonic()
            print(f"Target seen at head yaw {yaw:+d} degrees, image error {seen['error']:+.3f}")
            # Account for the target's position *inside* the turned camera frame.
            # This avoids treating a target at the right edge as centered just
            # because the head is at +30 degrees.
            apparent_angle = yaw - seen["error"] * 30.0
            if abs(apparent_angle) >= 10:
                direction = "turn_left" if apparent_angle > 0 else "turn_right"
                self.scan_reoriented = True
                self.align_turns = 0
                if self.nav:
                    self.remember_target(apparent_angle, seen["area"], range_cm=seen.get("range_cm"))
                    self.turn_to(self.nav.heading + apparent_angle)
                else:
                    self.turn_toward(direction, steps=ALIGN_TURN_STEPS)
                return None
            self.set_head(0)
            self.align_direction = None
            self.align_turns = 0
            return self.detect_stable()
        self.set_head(0)
        return None

    def explore(self):
        """Search by rotating consistently. Never walk away from a lost target."""
        self.state = "SEARCH_ROTATE"
        self.set_head(0)
        if self.align_direction is not None and self.align_turns < MAX_ALIGN_TURNS:
            print(f"Reacquiring target: continuing {self.align_direction}")
            self.turn_toward(self.align_direction, steps=ALIGN_TURN_STEPS)
        else:
            if self.align_direction is not None:
                print("Alignment limit reached; returning to broad visual search")
                self.align_direction = None
                self.align_turns = 0
            print(f"No target: sustained {self.search_direction} search, {SEARCH_TURN_STEPS} steps")
            self.move(self.search_direction, steps=SEARCH_TURN_STEPS)
        self.step_count += 1

    def track(self, detection):
        """Turn decisively toward a sighting; approach only when centered."""
        if self.recognized_peer:
            return
        self.state = "TRACK_CAMERA"
        if self.head_yaw != 0:
            self.set_head(0)
            return
        error = detection["error"]
        area = detection["area"]
        self.detection_history.clear()
        self.lost_target_steps = 0
        self.last_target_time = time.monotonic()
        # Keep turning the same way unless a strong, stable opposite-side
        # detection shows we overshot. This suppresses left/right oscillation.
        if self.nav and abs(error) > ALIGN_TOLERANCE:
            # error > 0 means the target is right of center, i.e. a negative (rightward) bearing
            bearing = -error * CAM_HALF_FOV_DEG
            self.remember_target(bearing, area, range_cm=detection.get("range_cm"))
            # Tolerance must exceed what one turn step can resolve, or the dog dithers
            # left/right in place; the camera re-measures after every turn anyway.
            self.turn_to(self.nav.heading + bearing,
                         tol=max(ALIGN_TOLERANCE * CAM_HALF_FOV_DEG, 0.6 * self.deg_per_step))
            self.step_count += 1
            return
        if abs(error) > ALIGN_TOLERANCE:
            desired = "turn_left" if error < 0 else "turn_right"
            if self.align_direction and desired != self.align_direction and abs(error) < TURN_CONFIRM_TOLERANCE:
                print(f"Small opposite correction {error:+.3f}; holding heading for another frame")
                self.align_direction = None
                self.align_turns = 0
                return
            self.align_turns = 0 if desired != self.align_direction else self.align_turns
            self.turn_toward(desired, steps=ALIGN_TURN_STEPS)
        else:
            self.align_direction = None
            self.align_turns = 0
            # Only judge "near" once centered, so we never sit while facing the wrong way.
            dist = self.read_distance()
            if self.ident_required and not self.peer_confirmed():
                if not self.identify_peer(detection.get("bbox")):
                    self.mark_ignored(error)
                    return
            self.remember_target(0.0, area, dist, range_cm=detection.get("range_cm"))
            if self.near_enough(area, dist, detection.get("range_cm")):
                self.state = "VISUAL_NEAR_TARGET"
                self.near_since = None  # hold timer starts in near_target_hold()
                print(f"Centered and near (area={area:.4f}, distance={dist}); confirming")
                return
            self.state = "APPROACH"
            print(f"Target centered, area={area:.4f}, distance={dist}; one forward step")
            if self.nav:
                fused = self.fused_range()
                steps = self.closing_hop_steps(fused if fused is not None
                                               else self.estimate_range(area, dist, detection.get("range_cm")))
                print(f"Closing in: {steps} steps")
                self.move("forward", steps=steps, distance=dist)
            else:
                self.move("forward", distance=dist)
        self.step_count += 1

    def near_target_hold(self):
        """Confirm the peer before latching: pink must stay centered and near for
        RECOGNIZE_HOLD_SEC. A brief false positive drops out and search resumes."""
        self.state = "VISUAL_NEAR_TARGET"
        self.set_head(0)
        seen = self.detect_stable()
        dist = self.read_distance()
        centered = seen is not None and abs(seen["error"]) <= TURN_CONFIRM_TOLERANCE
        if centered and self.camera.confirm_dog and not seen["dog"]:
            print("Pink is centered but vilib sees no dog around it; not confirming")
            centered = False
        rc = seen.get("range_cm") if seen is not None else None
        near_by_size = ((rc <= MEET_CM + 10) if rc is not None
                        else (seen is not None and seen["area"] >= TARGET_RESTART_AREA))
        still_near = centered and (near_by_size or (dist is not None and dist <= NEAR_DISTANCE_CM))
        if still_near and self.ident_required and not self.peer_confirmed():
            if not self.identify_peer(seen.get("bbox")):
                self.mark_ignored(seen["error"])
                still_near = False
        if not still_near:
            print("Near-target condition lost; resuming search/tracking")
            self.near_since = None
            self.state = "SEARCH"
            return
        now = time.monotonic()
        if self.near_since is None:
            self.near_since = now
        held = now - self.near_since
        print(f"Confirming peer {held:.1f}/{RECOGNIZE_HOLD_SEC}s: "
              f"area={seen['area']:.4f}, distance={dist}")
        if held >= RECOGNIZE_HOLD_SEC:
            self.sit_and_howl_on_recognition()
        else:
            self.stop_event.wait(0.2)

    def run(self):
        threading.Thread(target=self.receiver, daemon=True).start()
        threading.Thread(target=self.heartbeat, daemon=True).start()
        try:
            while not self.stop_event.is_set():
                if not self.peer_ok():
                    if not self._wait_logged:
                        print("No heartbeat from the peer for 3 s: standing still until it returns "
                              "(is the other dog still running, and is --peer its IP?)")
                        self._wait_logged = True
                    self.state = "WAIT_PEER"
                    time.sleep(0.2)
                    continue
                if self._wait_logged:
                    print("Peer heartbeat is back; resuming")
                    self._wait_logged = False
                self.status_line()
                if self.recognized_peer:
                    # Keep the video and bounding boxes updating while sitting, and
                    # release the latch if the pink target stays gone (false positive
                    # or the peer left).
                    self.state = "RECOGNIZED_SITTING"
                    det = self.camera.detect()
                    now = time.monotonic()
                    if det is not None and det["area"] >= self.min_target_area:
                        self.last_seen_sitting = now
                    elif now - self.last_seen_sitting > RELEASE_AFTER_SEC:
                        self.release_recognition()
                        continue
                    self.stop_event.wait(0.15)
                    continue
                if self.state == "VISUAL_NEAR_TARGET":
                    self.near_target_hold()
                    continue
                # Look straight ahead first; then sweep the head.
                if self.head_yaw != 0:
                    self.set_head(0)
                detection = self.detect_stable()
                if self.recognized_peer:
                    continue
                if detection is not None and self.is_ignored(detection["error"], self.head_yaw):
                    print("Pink in an ignored direction; searching elsewhere")
                    detection = None
                if detection is not None:
                    self.track(detection)
                    continue
                if self.step_count >= MAX_STEPS:
                    self.state = "SEARCH_LIMIT"
                    break
                self.state = "SEARCH"
                # --nav: head for the remembered target position before anything else.
                if self.nav and self.go_toward_estimate():
                    continue
                # --approach: the camera sees nothing, so use sound to get closer.
                # After the hop the loop restarts and the camera looks first.
                if self.sound_enabled and self.sound_seek():
                    continue
                if self.nav:
                    self.systematic_search()
                    continue
                # Head is already centered and just saw nothing: don't re-sample it.
                detection = self.visual_scan(skip_center=True)
                if self.recognized_peer:
                    continue
                if detection is not None:
                    self.track(detection)
                elif self.scan_reoriented:
                    self.scan_reoriented = False
                    print("Reoriented toward target; reacquiring camera")
                elif self.peer_ok() and not self.stop_event.is_set():
                    self.explore()
        except KeyboardInterrupt:
            print("Interrupted")
        except Exception as exc:
            self.state = "FAULT"
            print("Fatal controller error:", repr(exc))
        finally:
            self.stop_event.set()
            if self.nav:
                self.nav.stop()
            self.send("STOP")
            try:
                self.dog.wait_all_done()
                self.dog.close()
            finally:
                self.web_server.shutdown()
                self.web_server.server_close()
                self.camera.close()
                self.sock.close()
            print("Stopped:", self.state)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--id", choices=["A", "B"], help="this dog's id (required unless --sound-test)")
    p.add_argument("--peer", help="the other dog's IP address (required unless --sound-test)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--speed", type=int, default=MOVE_SPEED, choices=range(60, 151, 10), metavar="{60,70,...,150}",
                   help="PiDog gait speed command (default: 120); test carefully")
    p.add_argument("--invert-turn", action="store_true",
                   help="Swap left/right body turn commands if physical orientation is reversed")
    p.add_argument("--channel-order", choices=["bgr", "rgb"], default="bgr",
                   help="Interpret Picamera2 RGB888 array as BGR (default) or RGB")
    p.add_argument("--web-port", type=int, default=8080,
                   help="Local HTTP camera stream port (default: 8080)")
    p.add_argument("--port", type=int, default=PORT,
                   help=f"UDP port this dog listens on (default: {PORT})")
    p.add_argument("--peer-port", type=int, default=None,
                   help="UDP port the peer listens on (default: same as --port)")
    p.add_argument("--approach", action="store_true",
                   help="Find the peer by sound, then walk to it with the camera and sit only "
                        "when near it (default: sit and howl as soon as the peer is seen)")
    p.add_argument("--no-sound", action="store_true",
                   help="With --approach, skip the sound hops and use the camera scan only")
    p.add_argument("--sound-offset", type=float, default=SOUND_FRONT_OFFSET_DEG,
                   help="Raw sensor angle that means straight ahead (default: 0)")
    p.add_argument("--sound-invert", action="store_true",
                   help="Flip left/right if --sound-test shows them swapped")
    p.add_argument("--confirm-dog", action="store_true",
                   help="Also run vilib's object detector and only confirm the peer when "
                        "a 'dog' box surrounds the pink note (slower; COCO may miss a toy robot)")
    p.add_argument("--meet", action="store_true",
                   help="Both dogs walk toward each other: implies --approach, --nav and --identify, "
                        "shares range estimates over UDP, and closes the fused distance in sized hops")
    p.add_argument("--anchor", action="store_true",
                   help="With --nav/--meet: never relocate while searching; only sweep in place "
                        "(use on ONE dog so the other does the exploring)")
    p.add_argument("--marker", action="store_true",
                   help="Find the peer by its ArUco marker instead of pink (dog A wears marker 0, "
                        "dog B marker 1). The marker ID identifies the peer; its size gives range.")
    p.add_argument("--marker-cm", type=float, default=6.0,
                   help="Printed width of the marker's black square in cm (default 6)")
    p.add_argument("--focal-px", type=float, default=554.0,
                   help="Camera focal length in pixels. Calibrate: with the marker D cm away, if the "
                        "log shows range R, use focal * D / R")
    p.add_argument("--make-markers", action="store_true",
                   help="Write marker_0.png and marker_1.png to print, then exit")
    p.add_argument("--identify", action="store_true",
                   help="Before approaching a pink target, ask the peer to flash its light bar yellow "
                        "and check the camera sees it (needs --nav; run it on BOTH dogs)")
    p.add_argument("--nav", action="store_true",
                   help="IMU heading + odometry: closed-loop turns, sector search, target position "
                        "memory and range-based path choice (works with or without --approach)")
    p.add_argument("--imu-axis", choices=["x", "y", "z"], default="x",
                   help="Gyro axis that measures turning about the vertical (default: x; confirm with --imu-test)")
    p.add_argument("--imu-sign", type=int, choices=[-1, 1], default=1,
                   help="Use -1 if turning left makes the heading go down in --imu-test")
    p.add_argument("--gyro-scale", type=float, default=GYRO_DPS_PER_COUNT,
                   help="Degrees per second per raw gyro count (default 1/16.4). If a hand-turn of "
                        "90 deg reads R deg, use scale * 90 / R")
    p.add_argument("--cm-per-step", type=float, default=CM_PER_STEP,
                   help="Forward distance per gait step in cm (measure it; default 6)")
    p.add_argument("--imu-test", action="store_true",
                   help="Print raw gyro and integrated heading for 60 s (turn the dog by hand), then exit")
    p.add_argument("--sound-test", action="store_true",
                   help="Just print sound-sensor angles for 60 s (clap around the dog), then exit")
    args = p.parse_args()
    if args.make_markers:
        make_markers()
    elif args.sound_test:
        sound_test(args.sound_offset, args.sound_invert)
    elif args.imu_test:
        imu_test(args.imu_axis, args.imu_sign, args.gyro_scale)
    else:
        if not args.id or not args.peer:
            p.error("--id and --peer are required unless --sound-test is used")
        if args.identify and not (args.nav or args.meet):
            p.error("--identify needs --nav (or use --meet)")
        Robot(args.id, args.peer, dry_run=args.dry_run, move_speed=args.speed,
              invert_turn=args.invert_turn, web_port=args.web_port,
              channel_order=args.channel_order, udp_port=args.port,
              peer_port=args.peer_port, approach=args.approach or args.meet,
              use_sound=not args.no_sound, sound_offset=args.sound_offset,
              sound_invert=args.sound_invert, confirm_dog=args.confirm_dog,
              nav=args.nav or args.meet, imu_axis=args.imu_axis, imu_sign=args.imu_sign,
              gyro_scale=args.gyro_scale, cm_per_step=args.cm_per_step,
              identify=args.identify or args.meet, marker=args.marker,
              marker_cm=args.marker_cm, focal_px=args.focal_px, anchor=args.anchor).run()