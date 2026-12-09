---
name: run_command
description: Run a safe read-only system command on the Raspberry Pi (e.g. uptime, df -h, free -h, vcgencmd measure_temp, hostname -I, ls) when the user asks about the Pi or system status.
action: run_command
parameters: command:string:The safe read-only command to execute (no sudo, rm, reboot, shutdown, or shell pipes)
---
Built-in skill for safe Raspberry Pi system queries. Dangerous/destructive commands are blocked automatically.
