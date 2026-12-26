"""Copy stdin to stdout and append it to the file named on the command line (used by the tools/run_*.bat files).
Reads and writes UTF-8 whatever the console's code page, replacing what cannot be decoded."""
import sys

path = sys.argv[1]
for stream in (sys.stdin, sys.stdout):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
with open(path, "a", encoding="utf-8", errors="replace") as f:
    for line in sys.stdin:
        sys.stdout.write(line)
        sys.stdout.flush()
        f.write(line)
