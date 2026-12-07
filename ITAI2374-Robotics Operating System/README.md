**Houston City College | Applied AI & Robotics**  
**ITAI-2374: Robot Operating Systems & Platforms**  
**Collaborative Final Project | Groups 4 & 6 | Fall 2026**

# Pidog autonomous peer detection and pathfinding

## Project Overview

In this project, the PiDogs for Group 4 and 6 are configured to run an autonomous peer detection and pathfinding program to move through an unknown environment and respond by sitting down and howling when they find each other. This is achieved by the following:

- UDP connection over WiFi - The PiDog knows its peer's IP address and continuously sends heartbeat packets to inform on its status to the peer.

- Ultrasonic sensor rangefinding - The PiDog uses the distance ahead to prevent running into obstacles

- Onboard speaker and microphone array - The PiDog kit contains a directional microphone array beneath the Raspberry Pi which returns the angle of direction for a sharp sound in its vicinity. Using the onboard speaker, The PiDog can call to it's peer and give a direction of travel objective.

- Pi Camera - Using the Raspberry Pi camera in the PiDog's nose, the dog will continuously monitor for a color target that identifies its peer and trigger the final objective, sitting and howling.

## Final Project Video

[Watch Final Project Compilation](Videos/Chorizo_and_PiDough_Final_Project_Compilation_GitHub.mp4) - in Videos Folder

## 🤝 Cooperative Search

The controllers use UDP messages to coordinate two PiDogs on a local network. The baseline approach looks for a pink marker with camera-based color filtering and stable detections. Other versions add or explore acoustic homing, target verification, marker-based identity, navigation, and browser monitoring.

**Important version difference:** The current [`cooperative_pidog_v4_5.py`](Scripts/cooperative_pidog_v4_5.py) uses an acoustic beacon and stable pink detection to trigger a **lie-down and howl** behavior. It does **not** use ultrasonic collision sensing. The separate [`cooperative_pidog_ArUcoMarker_v4_5.py`](Scripts/cooperative_pidog_ArUcoMarker_v4_5.py) implements a different, broader experimental set of options, including ArUco markers and ultrasonic gating. Consult the matching documentation for the version you run.

These are supervised experimental robotics controllers. Successful detection clips and failed trials are both part of the testing record. Neither reliable rendezvous nor collision-free movement is guaranteed.

## ⚙️ Hardware and Software

The project uses two SunFounder PiDog robots with Raspberry Pi 5 computers, servos, cameras, wireless networking, and platform sensors. The documented technologies include Python, the SunFounder PiDog library, OpenCV, Picamera2/Vilib (depending on the script), UDP networking, and robot-control utilities. Optional controller modes use sound direction, IMU, ultrasonic sensing, and ArUco markers.

**To run a controller:** start with the existing [Scripts/README.md](Scripts/README.md). Its commands and requirements apply specifically to `cooperative_pidog_v4_5.py`; the [alternative-feature guide](Scripts/pidog_cooperative_scripts_readme.md) covers the ArUco-capable controller. Do not assume the flags and behavior are interchangeable between versions.

## 🧪 Testing and Limitations

The repository includes recordings labeled as successful and failed detection trials, plus individual Chorizo demonstrations. Some features were tested in the classroom; other capabilities were documented from source or remain experimental. In particular:

- Color-marker detection can confuse similarly colored objects with a robot.
- Sound localization can be affected by environmental noise and reflections.
- Dead-reckoning and IMU turn estimates can drift.
- The base v4.5 cooperative controller has **no ultrasonic obstacle avoidance**.
- The story rehearsal is not connected to a fully autonomous eight-scene performance in this repository.

Use both robots only under close supervision in a clear, level area. For version-specific cautions, read the [technical README](Scripts/README.md).
