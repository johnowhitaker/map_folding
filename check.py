"""Regression and differential checks for the square counter."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
COUNTER = ROOT / 'build' / 'fold'
EXPECTED = [None, 1, 8, 1368, 300608, 186086600, 123912532224, 129950723279272]


def count(n, *args):
    cmd = [str(COUNTER), str(n), '4', *map(str, args)]
    return int(subprocess.check_output(cmd, text=True))


def check(label, got, expected):
    if got != expected:
        raise SystemExit(f'{label} gave {got}, expected {expected}')
    print(f'OK {label} = {got}', flush=True)


for n in range(1, 7):
    check(f'{n}x{n}', count(n, '--check'), EXPECTED[n])
check('three interleaved 6x6 slices',
      sum(count(6, '--start', i, '--stride', 3) for i in range(3)), EXPECTED[6])
for n in [7, 8]:
    subset = ['--start', 13, '--limit', 32, '--stride', 107]
    # Each interior is independently counted without rotating or memoizing.
    count(n, *subset, '--check')
    print(f'OK {n}x{n} differential check', flush=True)
check('9x9 first interior', count(9, '--limit', 1, '--check'), 480909960)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'resume.json'
    path.write_text(json.dumps(dict(order='spiral-v1', n=5, next=6,
                                    count=count(5, '--limit', 6),
                                    seconds=0, complete=False)))
    cmd = [sys.executable, str(ROOT / 'sweep.py'), '5', '--threads', '2',
           '--checkpoint', str(path)]
    check('resumed 5x5', int(subprocess.check_output(cmd)), EXPECTED[5])
    state = json.loads(path.read_text())
    if not state['complete'] or state['next'] != 11:
        raise SystemExit('invalid final checkpoint')
    check('finished checkpoint', int(subprocess.check_output(cmd)), EXPECTED[5])
if '--long' in sys.argv:
    check('7x7', count(7), EXPECTED[7])
    check('8x8 first 100000', count(8, '--limit', 100000), 35390073426944)
