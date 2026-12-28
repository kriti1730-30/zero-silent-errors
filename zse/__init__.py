import sys

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="replace")  # Windows writes files in an old alphabet without the rupee sign, and would stop there
