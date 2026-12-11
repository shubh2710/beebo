---
name: read_file
action: read_file
description: Read and analyze a file uploaded by the user in the current session to answer questions about it. File contents are temporary and NOT saved to long-term memory.
parameters: filename:string:Optional filename to read (blank for latest uploaded file); query:string:Optional keywords to search inside the file
---

Use this whenever the user asks about an uploaded file, document, code, CSV, JSON, or note.
