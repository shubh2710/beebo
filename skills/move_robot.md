---
name: move_robot
action: move_robot
description: Drive the 2WD robot motors (L298N) forward, backward, left, right, or stop whenever the user asks BEEBO to move or turn.
parameters: direction:string:One of forward, backward, left, right, stop; speed:integer:Motor speed percent 20 to 100 (default 65); duration_s:number:Move duration in seconds 0.2 to 5.0 (default 1.0)
---

Use this when the user asks BEEBO to move forward, go back, turn left, turn right, or stop.
