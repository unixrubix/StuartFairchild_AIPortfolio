# Pidog autonomous peer detection and pathfinding

**Project:** Cooperative Pidog
**Version:** 4.5
**Author:** Stuart Fairchild
**Tool:** LLM assisted coding by ChatGPT-6.2

## Installation and Usage Quickstart

Copy cooperative_pidog_v4_5.py to both pidogs.

```
scp cooperative_pidog_v4_5.py <user>@<ipaddress>:~/<desinationfolder>
```

Make sure python and other dependencies are installed

```bash
sudo apt update
sudo apt install python3-picamera2 python3-opencv python3-numpy
```

Run the script on both pidogs, with --id and --peer set

```
python cooperative_pidog_v4_5.py --id <A or B> --peer <peer ip address>
```

## Hardware requirements

| Component                                   | Quantity |
| ------------------------------------------- | -------: |
| SunFounder PiDog V2                         |        2 |
| Raspberry Pi 5                              |        2 |
| Compatible PiDog camera                     |        2 |
| Pink sticky note or other solid pink marker |        2 |
| Working onboard speaker (especially B)      |        2 |
| Working Sound Direction Module on A         |        1 |
| Wi-Fi network accessible to both robots     |        1 |

B does not need a functioning direction sensor for acoustic homing. Both robots need their cameras and the standard PiDog motion hardware. Place markers where the other robot's camera can see them.

## Features

- Cooperative UDP heartbeat and peer monitoring.
- Asymmetric search patterns to reduce repetitive circling.
- Acoustic beacon from PiDog B using the built-in `single_bark_1` sound at volume 100.
- Sound direction estimation on PiDog A using the onboard V2 Sound Direction Module.
- OpenCV HSV pink-marker detection and five-frame stability checking.
- Browser-based live camera feed, detection overlays, and click-to-calibrate color threshold.
- Blue identification light for A and green for B.
- Automatic lie-down and howl on recognition.

## Full Software installation

Install Raspberry Pi OS and complete SunFounder's PiDog installation and servo calibration on both robots first. Follow the [official PiDog repository](https://github.com/sunfounder/pidog) and [documentation](https://docs.sunfounder.com/projects/pidog/en/latest/). Use the instructions appropriate to your board and OS version.

Install the camera and image-processing dependencies if missing:

```bash
sudo apt update
sudo apt install python3-picamera2 python3-opencv python3-numpy
```

Verify imports using the same Python interpreter and privileges that will run the controller:

```bash
sudo python3 -c 'import cv2, numpy, picamera2, pidog; print("Imports OK")'
```

Copy `cooperative_pidog_v4_5.py` to both robots. No Flask server or cloud AI service is required.

## Network configuration

Connect both robots to the same reachable network. Find their addresses with `hostname -I` and substitute the actual addresses in the commands below. DHCP reservations are recommended.

| Robot | Example IP    | Role                 | LED   |
| ----- | ------------- | -------------------- | ----- |
| A     | 192.168.1.101 | Acoustic listener    | Blue  |
| B     | 192.168.1.102 | Acoustic transmitter | Green |

Allow UDP port **50555** between robots and TCP port **8080** from the monitoring computer to each robot. Heartbeats are sent every 0.2 seconds; the peer timeout is 3 seconds. New navigation actions are inhibited when the peer is unavailable, but an already-running gait may finish.

## Running the controller

On PiDog A:

```bash
sudo python3 cooperative_pidog_v4_5.py --id A --peer 192.168.1.102 --speed 120
```

On PiDog B:

```bash
sudo python3 cooperative_pidog_v4_5.py --id B --peer 192.168.1.101 --speed 120
```

Start both programs. The robots wait for peer heartbeats before searching. For initial supervised tests, consider `--speed 60`. Stop with Ctrl+C; the controller sends a STOP message to its peer and attempts to release hardware resources. Restart both programs for a new recognition session.

## How it works

```mermaid
flowchart TD
    S[Start and wait for peer heartbeat] --> R{Robot ID}
    R -->|A| A[Listen for B beacon announcement]
    R -->|B| B[Announce and play single_bark_1]
    A --> D{Consistent sound bearing?}
    D -->|Yes| T[Turn toward bearing]
    D -->|No| V[Scan for pink marker]
    T --> V
    B --> V
    V --> C{Stable pink detection?}
    C -->|No| E[Perform role-specific search movement]
    E --> R
    C -->|Yes| L[Lie down and howl]
    L --> H[Remain lying and update camera]
```

### Acoustic navigation

B attempts a beacon at intervals of at least 9 seconds while unrecognized and connected to A. It sends a `SOUND_START` UDP message, waits 0.25 seconds, and calls `dog.speak("single_bark_1", volume=100)`.

A opens a 3-second listening window after receiving the message. Its main navigation loop polls `dog.ears.isdetected()` and `dog.ears.read()` for up to 1.3 seconds within that window. It requires at least two valid readings and a circular consistency score of at least 0.65. This score measures agreement between bearings, not a calibrated probability of accuracy.

The code assumes 0° is forward, 90° right, 180° rear, and 270° left. Bearings within approximately 22° of forward require no turn. Otherwise A requests 1–4 turn steps using an approximate 35° per-step conversion. A 5-second cooldown limits acoustic turns. Verify orientation and turn size on the actual robot.

### Visual search and recognition

A initially rotates left in three-step increments. B alternates right 2, left 4, right 6, and left 4 turn steps. Both scan with the head at -55°, -30°, 0°, 30°, and 55°.

The camera captures 640×480 frames. A stable target requires five consecutive similar detections with a minimum area fraction of 0.003. On the first stable detection, the robot latches recognition, calls `dog.do_action("lie", speed=20)`, then requests `dog.speak("howling")`. The recognition state is `RECOGNIZED_LYING`.

Recognition is independent on each robot and does not require mutual confirmation or physical proximity. Although the source retains visual approach logic and area thresholds, the recognition latch prevents subsequent gait commands after stable detection. B also stops beaconing after its own recognition, even if A has not recognized it yet.

## Camera monitoring and calibration

Open the following addresses using your robots' actual IPs:

- A: `http://192.168.1.101:8080/`
- B: `http://192.168.1.102:8080/`

| Endpoint                 | Purpose                                             |
| ------------------------ | --------------------------------------------------- |
| `/`                      | Browser monitoring and click-to-calibrate interface |
| `/video`                 | MJPEG camera stream                                 |
| `/status`                | JSON detection and navigation status                |
| `/calibrate?x=320&y=240` | Calibrate from a pixel coordinate (example only)    |

Click the middle of a visible pink marker in the browser feed to calibrate the hue. Repeat on each robot as needed. Calibration is held in memory and is not saved across restarts. If colors look swapped, try `--channel-order rgb`.

The stream may pause during blocking motion or while waiting for a peer. The HTTP service has no authentication; use only on a trusted network and do not expose it to the internet.

## Command-line options

| Option                     | Default  | Description                                                                                                    |
| -------------------------- | -------- | -------------------------------------------------------------------------------------------------------------- |
| `--id A` or `--id B`       | Required | Robot identity and acoustic role                                                                               |
| `--peer IP`                | Required | Other robot's IP address                                                                                       |
| `--speed N`                | 120      | Gait speed, 60–150 in increments of 10                                                                         |
| `--web-port N`             | 8080     | Local camera HTTP port                                                                                         |
| `--channel-order bgr\|rgb` | bgr      | Camera channel interpretation                                                                                  |
| `--invert-turn`            | Off      | Reverse body turn commands                                                                                     |
| `--dry-run`                | Off      | Suppress most navigation movements and sound playback; still initializes hardware and commands a startup stand |
| `--allow-blind-forward`    | Off      | Enables one forward step after each full B search cycle; despite the outdated CLI help, this flag is active    |

**Do not treat dry-run as a motion-free simulation. Leave blind forward disabled unless testing in a fully cleared, supervised area.**

## Troubleshooting

| Symptom                         | Suggested checks                                                                                                                              |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `WAIT_PEER`                     | Check peer IPs, Wi-Fi connectivity, firewall and UDP 50555. Ensure both programs are running.                                                 |
| B does not bark                 | Verify the installed `single_bark_1` sound, speaker connection, volume and Python environment.                                                |
| A never reports a bearing       | Test A's direction module separately. Check cable with power disconnected, confirm `dog.ears` API, and check for `SOUND_START` announcements. |
| A hears sound but does not turn | Fewer than two readings, low consistency, forward bearing, cooldown or missed listening window may explain it.                                |
| Robot turns the wrong way       | Test the sensor orientation and consider `--invert-turn` for reversed physical gait commands.                                                 |
| Pink marker not detected        | Calibrate each camera, improve lighting, verify marker visibility and channel order.                                                          |
| Lies down too early             | Current recognition triggers on stable color, not distance or confirmed robot identity.                                                       |
| Camera feed unavailable         | Check TCP port, camera connection, peer heartbeat and whether another program owns the camera.                                                |

### Standalone speaker test (B)

Stop the cooperative controller before running hardware tests. Save the following as `test_speaker.py` and run with the same Python environment as the controller. Start at a moderate volume.

```python
from pidog import Pidog
import time

dog = Pidog()
try:
    dog.speak("single_bark_1", volume=50)
    time.sleep(3)
finally:
    dog.close()
```

### Standalone direction test (A)

```python
from pidog import Pidog
import time

dog = Pidog()
try:
    while True:
        if dog.ears.isdetected():
            print("Bearing:", dog.ears.read())
        time.sleep(0.05)
except KeyboardInterrupt:
    pass
finally:
    dog.close()
```

Test with sounds from different directions. The sensor reports direction, not sound identity or distance.

## Safety and known limitations

- Experimental software; no guarantee of collision avoidance or successful rendezvous. Ultrasonic ranging is not used.
- Supervise both robots on a clear, level floor away from stairs, people, pets and obstacles. Keep a physical power-off option available.
- Sound reflections, ambient noise, servo noise and missed listening windows can cause incorrect or absent acoustic bearings. Listening is not continuous while A executes blocking actions.
- Pink objects can cause false recognition. There is no unique visual identity check or mutual recognition handshake.
- Maximum software volume is not a calibrated sound-pressure level. Avoid loud playback near ears or animals.
- Search stops after the configured 150 exploration iterations if recognition has not occurred; this is not a strict bound on every motion command.
- The v4.5 filename is authoritative; its internal opening docstring still says v4.4.
- Hardware behavior depends on the installed PiDog library and sound files. This documentation is based on source inspection, not a new physical robot test.

## Version history

| Version | Main changes                                                                                                                                                |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2.0     | Initial available beacon/explorer implementation: camera-based color detection, UDP peer heartbeat, ultrasonic distance checks and cooperative rendezvous.  |
| 3.1     | Both robots become active explorers; RGB lightbar support, stable visual detection and detection reset after movement.                                      |
| 3.2     | Increased movement speed from 20 to 60; added head scanning and target reacquisition after head/body movement.                                              |
| 3.3     | Added ultrasonic reading retries and settling delays to improve range measurement reliability.                                                              |
| 3.4     | Added ultrasonic warm-up, recovery attempts and range-fault states; prevented movement when range was unknown.                                              |
| 3.5     | Increased movement speed to 90; added continuous head sweeps, recoverable obstacle waiting and near-target holding without stopping the peer.               |
| 3.6     | Removed ultrasonic navigation dependency; introduced camera-only tracking, apparent target-area stopping thresholds and optional blind forward exploration. |
| 3.7     | Increased default movement speed to 120 and introduced configurable `--speed` (60–150).                                                                     |
| 3.8     | Improved sustained body rotation and target alignment to reduce left/right oscillation; added `--invert-turn`.                                              |
| 3.9     | Introduced browser-based MJPEG camera streaming, detection overlays, status reporting and configurable `--web-port`.                                        |
| 4.0     | Switched to pink sticky-note targets, added click-to-calibrate hue and configurable RGB/BGR camera channel ordering.                                        |
| 4.1     | Added howling on stable visual recognition with a 15-second cooldown.                                                                                       |
| 4.2     | Added sit-and-howl recognition behavior and a latched seated state.                                                                                         |
| 4.3     | Introduced asymmetric search: A retains rotational searching while B uses alternating unequal turn arcs.                                                    |
| 4.4     | Added acoustic homing: B emits a sound beacon and A uses its sound direction module to estimate bearing and turn toward B.                                  |
| 4.5     | Changed recognition from sitting to lying down; replaced the unavailable bark name with built-in `single_bark_1` at volume 100.                             |

## Future improvements

- Explicit acoustic ready/acknowledgment handshake and independent listening loop.
- Keep B beaconing until A confirms recognition.
- Unique visual markers and mutual recognition confirmation.
- Calibrated turning angles and reliable obstacle sensing.
- Persistent camera calibration and configurable beacon parameters.

## Credits

Built using SunFounder's PiDog Python library, Raspberry Pi Picamera2, OpenCV and NumPy. No project license has been specified; consult the upstream projects for their respective license terms.
