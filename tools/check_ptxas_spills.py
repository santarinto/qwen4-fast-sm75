"""Fail closed if verbose ptxas output is absent or reports stack or spills."""
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text()
properties = re.findall(r'Function properties for [^\n]+\n\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads', log)
if not properties or len(properties) != log.count('Function properties for '):
    sys.exit('Incomplete verbose ptxas function properties')
if any(any(int(n) for n in row) for row in properties):
    sys.exit('Nonzero ptxas stack frame or register spills')
print(f'{len(properties)} ptxas function reports: zero stack frame, spill stores and spill loads')
