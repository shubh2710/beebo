---
name: remember_memory
action: remember_memory
description: Save an important fact to long-term persistent memory (names, locations, maps, notes, schedules, preferences, tasks) when the user asks you to remember something or shares key personal info. Never save full conversations or temporary file contents.
parameters: fact:string:Short clear fact to remember; category:string:One of name, location, map, note, schedule, preference, task, general
---

Use this whenever the user says "remember ...", tells you their name, preferences, schedule, location, or an important note/task. Always confirm to the user after saving.
