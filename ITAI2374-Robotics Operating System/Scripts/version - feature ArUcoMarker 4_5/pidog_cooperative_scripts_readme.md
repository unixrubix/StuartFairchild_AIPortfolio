# Cooperative PiDog Homing Scripts

Experimental Python controllers for two SunFounder PiDog robots (Raspberry Pi 5) to locate, identify, and rendezvous with one another over a local UDP network.

## Scripts Overview

* **`cooperative_pidog_v4_2.py`** (Baseline / Camera-Only)
  * Uses `Picamera2` and OpenCV to scan for a pink target (e.g., a sticky note on the peer robot).
  * Upon achieving a stable detection, the dog sits down and howls.
* **`cooperative_pidog_ArUcoMarker_v4_5.py`** (Full Feature / Multi-Sensor)
  * Uses `vilib` for camera capture and adds support for **ArUco fiducial markers**, **sound-direction homing** (`dog.ears`), **ultrasonic obstacle gating**, **IMU dead-reckoning navigation** (`--nav`), **LED flash peer verification** (`--identify`), and **cooperative rendezvous** (`--meet`).

---

## Quick Start

Both robots must be on the same local network and run simultaneously. Assign one robot `--id A` and the other `--id B`, pointing each to the other's IP address.

### Basic Usage (Sit-on-Sight)
```bash
# On PiDog A
python3 cooperative_pidog_ArUcoMarker_v4_5.py --id A --peer <IP_OF_DOG_B>

# On PiDog B
python3 cooperative_pidog_ArUcoMarker_v4_5.py --id B --peer <IP_OF_DOG_A>
```

### Cooperative Rendezvous (`--meet` with ArUco Markers)
1. **Generate and print markers** (Dog A wears `marker_0.png`, Dog B wears `marker_1.png`):
   ```bash
   python3 cooperative_pidog_ArUcoMarker_v4_5.py --make-markers
   ```
2. **Run both dogs in meeting mode:**
   ```bash
   python3 cooperative_pidog_ArUcoMarker_v4_5.py --id A --peer <IP_OF_DOG_B> --meet --marker
   ```
   *(Optional: Add `--anchor` to one dog so it holds position and sweeps in place while the other searches.)*

---

## Live Stream & Color Calibration

Both scripts spin up a local MJPEG web server on port `8080` (configurable via `--web-port`):
* **Stream URL:** `http://<PIDOG_IP>:8080/video`
* **Calibration UI:** Open `http://<PIDOG_IP>:8080/` in a browser and click the center of the pink sticky note on the live feed to dynamically calibrate the HSV color threshold for current lighting conditions.

---

## Common CLI Flags (`v4.5`)

| Flag | Description |
| :--- | :--- |
| `--id {A,B}` | **Required.** Robot identifier (sets LED color: A=blue, B=green; sets ArUco target). |
| `--peer <IP>` | **Required.** IPv4 address of the partner PiDog. |
| `--approach` | Walk toward the peer using sound hops + camera instead of sitting immediately on sight. |
| `--meet` | Enables `--approach`, `--nav`, and `--identify`; shares range estimates so both dogs meet halfway. |
| `--marker` | Track ArUco markers (ID 0 and 1) instead of pink color blobs. |
| `--nav` | Enables IMU gyro heading tracking, odometry, closed-loop turns, and sector search. |
| `--identify` | Requires the peer to flash its RGB strip yellow before approaching a pink target. |
| `--dry-run` | Simulates gait and head movements without actuating servos. |
| `--speed <60..150>` | Sets gait speed (default: `120`). |

### Sensor Diagnostics & Utilities
Before running autonomous movement in a tight space, you can verify sensor orientation with these standalone test modes (no `--id` or `--peer` required):
* `--sound-test` — Prints raw and converted sound bearings for 60s when you clap around the robot. (Adjust with `--sound-offset` and `--sound-invert`).
* `--imu-test` — Calibrates gyro bias and prints integrated heading for 60s as you rotate the dog by hand. (Adjust with `--imu-axis`, `--imu-sign`, and `--gyro-scale`).

---

## Safety Notes
* Always supervise the robots in a cleared, level area.
* Ultrasonic range gating (`MIN_SAFE_DISTANCE_CM = 15.0`) helps prevent forward collisions in `v4.5`, but neither script guarantees full obstacle avoidance.