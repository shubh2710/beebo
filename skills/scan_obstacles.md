---
name: scan_obstacles
action: scan_obstacles
description: Scan surroundings with the servo-mounted ultrasonic distance sensor to measure obstacle distances (left, center, right) before moving or when asked.
parameters: mode:string:One of sweep, front, angle (default sweep); angle:integer:Servo angle 0 to 180 degrees when mode is angle (90 is center)
---

Use this when the user asks about obstacles, distances, or surroundings, or to check if the path ahead is clear.
