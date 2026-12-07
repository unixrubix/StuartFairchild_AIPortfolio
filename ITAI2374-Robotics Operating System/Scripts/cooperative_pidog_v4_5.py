#!/usr/bin/env python3
"""Experimental two-PiDog cooperative homing v4.5, Raspberry Pi 5.
Run with --id A or B and --peer IP. Supervise in a cleared, level area.
No guarantees of collision avoidance or rendezvous.
"""
import argparse
import json
import urllib.parse
import http.server
import socketserver
import socket
import threading
import time
from collections import deque

import cv2
import numpy as np
from picamera2 import Picamera2
from pidog import Pidog

PORT = 50555
HEARTBEAT_TIMEOUT = 3.0
MAX_STEPS = 150
MOVE_SPEED = 120  # Faster gait command; tune with --speed
HEAD_SPEED = 85
HEAD_SCAN_ANGLES = (-55, -30, 0, 30, 55)
# Visual stop is approximate, NOT collision avoidance. Calibrate in a clear area.
TARGET_STOP_AREA = 0.055
# A large apparent target can still be distant; this is not a distance measurement.
TARGET_RESTART_AREA = 0.035
SCAN_SETTLE_SEC = 0.18
LOST_TARGET_STEPS = 2
SEARCH_TURN_STEPS = 3  # Turn consistently instead of alternating tiny corrections
ALIGN_TURN_STEPS = 2
ALIGN_TOLERANCE = 0.12
TURN_CONFIRM_TOLERANCE = 0.24
MAX_ALIGN_TURNS = 12
SOUND_INTERVAL_SEC = 9.0
SOUND_LISTEN_SEC = 3.0
SOUND_TURN_COOLDOWN_SEC = 5.0
HOWL_COOLDOWN_SEC = 15.0  # Avoid howling continuously during tracking


class CameraDetector:
    def __init__(self, color, robot_id, channel_order="bgr"):
        self.channel_order = channel_order
        self.pink_hue = None
        self.calibration_lock = threading.Lock()
        self.latest_bgr = None
        self.camera = Picamera2()
        cfg = self.camera.create_video_configuration(main={"size": (640, 480), "format": "RGB888"})
        self.camera.configure(cfg)
        self.camera.start()
        time.sleep(1.0)
        self.color = color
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
        pixels = pixels[(pixels[:,1] >= 45) & (pixels[:,2] >= 45)]
        if len(pixels) < 10:
            raise ValueError("Patch is not sufficiently colorful; click solid pink")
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

    def detect(self):
        frame = self.camera.capture_array("main")
        bgr = self.to_bgr(frame)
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
            hue_ranges = [((center - 13) % 180, (center + 13) % 180)]
        for low, high in hue_ranges:
            spans = [(low, high)] if low <= high else [(0, high), (low, 179)]
            for lo, hi in spans:
                mask |= cv2.inRange(hsv, np.array((lo, 65, 55), dtype=np.uint8),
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
        self.publish(frame, detection)
        return detection

    def close(self):
        self.camera.stop()
        self.camera.close()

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


class Robot:
    def __init__(self, robot_id, peer_ip, dry_run=False, allow_blind_forward=False, move_speed=MOVE_SPEED, invert_turn=False, web_port=8080, channel_order="bgr"):
        self.robot_id = robot_id
        self.peer_ip = peer_ip
        self.role = "EXPLORER"  # Both robots search and approach
        self.target_color = "pink"  # Both PiDogs carry a pink sticky note
        self.led_color = "blue" if robot_id == "A" else "green"
        self.detection_history = deque(maxlen=5)
        self.min_target_area = 0.003
        self.dry_run = dry_run
        self.move_speed = move_speed
        self.invert_turn = invert_turn
        self.search_direction = "turn_left" if robot_id == "A" else "turn_right"
        self.align_direction = None
        self.align_turns = 0
        self.last_target_time = 0.0
        self.last_howl_time = -HOWL_COOLDOWN_SEC
        self.howl_lock = threading.Lock()
        self.recognition_lock = threading.Lock()
        self.recognized_peer = False
        self.allow_blind_forward = allow_blind_forward
        self.stop_event = threading.Event()
        self.peer_last = 0.0
        self.peer_state = None
        self.sound_listen_until = 0.0
        self.last_sound_turn = 0.0
        self.last_sound_emit = 0.0
        self.sound_emit_lock = threading.Lock()
        self.state = "START"
        self.step_count = 0
        self.head_yaw = 0
        self.turn_bias = 1
        self.lost_target_steps = 0
        self.scan_reoriented = False
        self.scan_index = 0
        # B uses alternating sweep arcs instead of endless one-way circles.
        # Forward travel remains explicitly opt-in without obstacle ranging.
        self.search_arc_index = 0
        self.search_pattern = "zigzag" if robot_id == "B" else "rotate"
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", PORT))
        self.sock.settimeout(0.2)
        self.dog = Pidog()
        self.enable_lightbar()
        self.camera = CameraDetector(self.target_color, self.robot_id, channel_order)
        self.camera.state_provider = lambda: (self.state, self.head_yaw)
        self.web_server = ThreadedHTTPServer(("0.0.0.0", web_port), CameraHandler)
        self.web_server.detector = self.camera
        self.web_server.stop_event = self.stop_event
        self.web_thread = threading.Thread(target=self.web_server.serve_forever, daemon=True)
        self.web_thread.start()
        print(f"Camera feed: http://<THIS_PIDOG_IP>:{web_port}/video (browser page at /)")
        self.dog.do_action("stand", speed=60)
        self.dog.wait_all_done()
        self.set_head(0)
        print(f"Camera-only navigation enabled: gait speed={self.move_speed}; no ultrasonic readings or collision guarantee")

    def enable_lightbar(self):
        """Set each robot's identifying color using the PiDog RGB strip API."""
        try:
            self.dog.rgb_strip.set_mode("monochromatic", self.led_color, 1)
            print(f"PiDog {self.robot_id}: light bar set to {self.led_color}")
        except Exception as exc:
            print(f"WARNING: light bar initialization failed: {exc!r}")
            print("Inspect dir(dog.rgb_strip) and verify the installed PiDog API.")

    def set_head(self, yaw):
        """Point the camera; positive yaw follows the PiDog head API convention."""
        if self.stop_event.is_set() or self.recognized_peer:
            return False
        yaw = max(-60, min(60, yaw))
        self.detection_history.clear()
        self.camera.stable_target = False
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
        }

    def detect_stable(self):
        """Sample consecutive frames without moving; reset after any body turn."""
        for _ in range(7):
            if self.stop_event.is_set() or not self.peer_ok():
                return None
            detection = self.camera.detect()
            if detection is not None:
                print("Target candidate:", detection)
            stable = self.stable_detection(detection)
            if stable is not None:
                print("Stable target:", stable)
                self.lie_and_howl_on_recognition()
                return stable
            time.sleep(0.04)
        return None

    def lie_and_howl_on_recognition(self):
        """Latch first stable pink detection: lie down once, howl, and remain lying down."""
        with self.recognition_lock:
            if self.recognized_peer:
                return
            self.recognized_peer = True
            self.state = "RECOGNIZED_LYING"

        print(f"PiDog {self.robot_id}: peer recognized; lying down and howling!")
        # This is called by the navigation thread, so gait commands are serialized.
        if not self.dry_run:
            try:
                self.dog.wait_all_done()
                self.dog.do_action("lie", speed=20)
                self.dog.wait_all_done()
            except Exception as exc:
                print(f"Lie action failed: {exc!r}")
        else:
            print("DRY RUN: lie")
        self.howl_on_sighting()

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

    def peer_ok(self):
        return time.monotonic() - self.peer_last < HEARTBEAT_TIMEOUT

    def send(self, typ="STATUS", **extra):
        msg = {"type": typ, "robot_id": self.robot_id, "state": self.state, **extra}
        try:
            self.sock.sendto(json.dumps(msg).encode(), (self.peer_ip, PORT))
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
                elif msg.get("type") == "SOUND_START" and self.robot_id == "A":
                    self.sound_listen_until = time.monotonic() + SOUND_LISTEN_SEC
                    print("PiDog A: B announced sound; listening for direction")
                elif msg.get("type") == "STOP":
                    self.stop_event.set()
            except socket.timeout:
                pass
            except (ValueError, OSError):
                if not self.stop_event.is_set():
                    time.sleep(0.05)

    def heartbeat(self):
        while not self.stop_event.is_set():
            self.send()
            self.stop_event.wait(0.2)

    def sound_beacon(self):
        """Only B emits the sound; do not emit after recognizing the other dog."""
        if self.robot_id != "B" or self.recognized_peer or not self.peer_ok():
            return
        now = time.monotonic()
        if now - self.last_sound_emit < SOUND_INTERVAL_SEC:
            return
        if not self.sound_emit_lock.acquire(blocking=False):
            return
        self.last_sound_emit = now
        try:
            self.send("SOUND_START")
            # Let A receive the UDP announcement before the sound plays.
            self.stop_event.wait(0.25)
            if self.stop_event.is_set() or self.recognized_peer:
                return
            print("PiDog B: emitting sound beacon (single_bark_1, volume 100)")
            if not self.dry_run:
                try:
                    self.dog.speak("single_bark_1", volume=100)
                except Exception as exc:
                    print(f"Sound beacon failed: {exc!r}; verify ~/pidog/sounds/single_bark_1.mp3 or .wav exists")
        finally:
            self.sound_emit_lock.release()

    def listen_for_beacon(self):
        """Only A uses the PiDog V2 sound-direction sensor.

        Sound directions may be noisy; use a small set of readings and the
        shortest turn. Camera confirmation is still required before lying down.
        """
        if self.robot_id != "A" or self.recognized_peer:
            return False
        now = time.monotonic()
        if now >= self.sound_listen_until or now - self.last_sound_turn < SOUND_TURN_COOLDOWN_SEC:
            return False
        ears = getattr(self.dog, "ears", None)
        if ears is None:
            print("PiDog A: no dog.ears interface; sound navigation unavailable")
            self.sound_listen_until = 0.0
            return False
        angles = []
        deadline = min(self.sound_listen_until, now + 1.3)
        while time.monotonic() < deadline and not self.stop_event.is_set():
            try:
                if ears.isdetected():
                    angle = ears.read()
                    if isinstance(angle, (int, float)) and 0 <= angle < 360:
                        angles.append(float(angle))
            except Exception as exc:
                print(f"PiDog A: sound sensor read failed: {exc!r}")
                self.sound_listen_until = 0.0
                return False
            self.stop_event.wait(0.12)
        if len(angles) < 2:
            print("PiDog A: no consistent sound direction from B")
            return False
        import math
        x = sum(math.cos(math.radians(a)) for a in angles)
        y = sum(math.sin(math.radians(a)) for a in angles)
        consistency = math.hypot(x, y) / len(angles)
        angle = math.degrees(math.atan2(y, x)) % 360
        print(f"PiDog A: sound bearing {angle:.0f} degrees; confidence {consistency:.2f}")
        if consistency < 0.65:
            return False
        self.last_sound_turn = time.monotonic()
        self.sound_listen_until = 0.0
        # PiDog sound module: 0 front, 90 right, 180 rear, 270 left.
        if angle <= 22 or angle >= 338:
            return False
        direction = "turn_right" if angle < 180 else "turn_left"
        steps = max(1, min(4, round(min(angle, 360-angle) / 35)))
        self.state = "ACOUSTIC_TURN"
        print(f"PiDog A: acoustic guidance -> {direction}, {steps} steps")
        self.align_direction = None
        self.align_turns = 0
        self.set_head(0)
        return self.move(direction, steps=steps)

    def move(self, action, steps=1):
        """Execute a bounded action; no ultrasonic collision protection."""
        if self.stop_event.is_set() or self.recognized_peer or not self.peer_ok():
            return False
        if action.startswith("turn"):
            self.detection_history.clear()
            if self.invert_turn:
                action = "turn_right" if action == "turn_left" else "turn_left"
        if self.dry_run:
            print("DRY RUN:", action, "steps:", steps)
            time.sleep(0.2)
            return True
        self.dog.do_action(action, step_count=steps, speed=self.move_speed)
        self.dog.wait_all_done()
        return not self.stop_event.is_set()

    def turn_toward(self, direction, steps=ALIGN_TURN_STEPS):
        """Turn in one direction and reacquire; never reverse on a single noisy frame."""
        self.align_direction = direction
        self.align_turns += steps
        self.search_direction = direction
        print(f"Aligning: {direction}, {steps} steps (total {self.align_turns})")
        self.set_head(0)
        return self.move(direction, steps=steps)

    def visual_scan(self):
        """Sweep the head, then commit to rotating toward an off-axis sighting."""
        self.scan_reoriented = False
        # Scan center first, then the side we're already rotating toward.
        if self.search_direction == "turn_left":
            angles = (0, 30, 55, -30, -55)
        else:
            angles = (0, -30, -55, 30, 55)
        for yaw in angles:
            if self.stop_event.is_set() or not self.peer_ok():
                return None
            self.set_head(yaw)
            seen = self.detect_stable()
            if seen is None:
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
                self.turn_toward(direction, steps=ALIGN_TURN_STEPS)
                return None
            self.set_head(0)
            self.align_direction = None
            self.align_turns = 0
            return self.detect_stable()
        self.set_head(0)
        return None

    def explore(self):
        """Search without committing to endless circular turns.

        B alternates widening left/right sweep arcs. Optional short forward
        advances are allowed only when explicitly requested in a clear area.
        """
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
            if self.search_pattern == "zigzag":
                # One cycle: right 2, left 4, right 6, left 4.
                # Alternating unequal arcs samples different bearings without
                # completing a full circle at every search attempt.
                arc = (( "turn_right", 2), ("turn_left", 4),
                       ("turn_right", 6), ("turn_left", 4))
                direction, steps = arc[self.search_arc_index % len(arc)]
                self.search_arc_index += 1
                self.search_direction = direction
                print(f"Zigzag search arc {self.search_arc_index}: {direction} {steps} steps")
                self.move(direction, steps=steps)
                if (self.allow_blind_forward and
                        self.search_arc_index % len(arc) == 0 and
                        not self.recognized_peer and self.peer_ok()):
                    print("Clear-area search: one forward step (blind forward enabled)")
                    self.move("forward", steps=1)
            else:
                print(f"No target: sustained {self.search_direction} search, {SEARCH_TURN_STEPS} steps")
                self.move(self.search_direction, steps=SEARCH_TURN_STEPS)
        self.step_count += 1

    def track(self, detection):
        """Turn decisively toward a sighting; approach only when centered."""
        self.state = "TRACK_CAMERA"
        if self.head_yaw != 0:
            self.set_head(0)
            return
        error = detection["error"]
        area = detection["area"]
        self.detection_history.clear()
        self.lost_target_steps = 0
        self.last_target_time = time.monotonic()
        if area >= TARGET_STOP_AREA:
            self.state = "VISUAL_NEAR_TARGET"
            self.align_direction = None
            print(f"Visual target appears large (area={area:.4f}); holding position")
            return
        # Keep turning the same way unless a strong, stable opposite-side
        # detection shows we overshot. This suppresses left/right oscillation.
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
            self.state = "APPROACH_CAMERA_ONLY"
            print(f"Target centered, apparent area={area:.4f}; one forward step")
            self.move("forward")
        self.step_count += 1

    def head_sweep_once(self):
        """Keep the head searching even while the robot is holding position.

        This is deliberately serialized with gait operations:
        concurrent servo calls from a separate thread can fight one another.
        """
        yaw = HEAD_SCAN_ANGLES[self.scan_index % len(HEAD_SCAN_ANGLES)]
        self.scan_index += 1
        self.set_head(yaw)
        seen = self.detect_stable()
        if seen is not None:
            print(f"Sweep target at head yaw {yaw:+d}: {seen}")
        return seen

    def near_target_hold(self):
        """Keep watching without ultrasonic distance measurements."""
        self.state = "VISUAL_NEAR_TARGET"
        self.set_head(0)
        seen = self.detect_stable()
        if seen is None:
            print("Target lost during visual hold; resuming search")
            self.state = "SEARCH"
        elif seen["area"] < TARGET_RESTART_AREA:
            print("Visual target looks smaller; resuming tracking")
            self.state = "SEARCH"
        else:
            print(f"Holding visually: target area={seen['area']:.4f}")
            self.stop_event.wait(0.4)

    def run(self):
        threading.Thread(target=self.receiver, daemon=True).start()
        threading.Thread(target=self.heartbeat, daemon=True).start()
        try:
            while not self.stop_event.is_set():
                if not self.peer_ok():
                    self.state = "WAIT_PEER"
                    time.sleep(0.2)
                    continue
                if self.recognized_peer:
                    # Keep the video and bounding boxes updating while lying down.
                    self.state = "RECOGNIZED_LYING"
                    self.camera.detect()
                    self.stop_event.wait(0.15)
                    continue
                if self.robot_id == "B":
                    self.sound_beacon()
                elif self.robot_id == "A" and self.listen_for_beacon():
                    continue
                if self.state == "VISUAL_NEAR_TARGET":
                    self.near_target_hold()
                    continue
                # Look straight ahead first; then sweep the head.
                if self.head_yaw != 0:
                    self.set_head(0)
                detection = self.detect_stable()
                if detection is not None:
                    self.track(detection)
                    continue
                if self.step_count >= MAX_STEPS:
                    self.state = "SEARCH_LIMIT"
                    break
                self.state = "SEARCH"
                detection = self.visual_scan()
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
    p.add_argument("--id", required=True, choices=["A", "B"])
    p.add_argument("--peer", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--speed", type=int, default=MOVE_SPEED, choices=range(60, 151, 10), metavar="{60,70,...,150}",
                   help="PiDog gait speed command (default: 120); test carefully")
    p.add_argument("--allow-blind-forward", action="store_true",
                   help="Deprecated: ignored for safety; searching now rotates in place")
    p.add_argument("--invert-turn", action="store_true",
                   help="Swap left/right body turn commands if physical orientation is reversed")
    p.add_argument("--channel-order", choices=["bgr", "rgb"], default="bgr",
                   help="Interpret Picamera2 RGB888 array as BGR (default) or RGB")
    p.add_argument("--web-port", type=int, default=8080,
                   help="Local HTTP camera stream port (default: 8080)")
    args = p.parse_args()
    Robot(args.id, args.peer, args.dry_run, args.allow_blind_forward, args.speed, args.invert_turn, args.web_port, args.channel_order).run()

