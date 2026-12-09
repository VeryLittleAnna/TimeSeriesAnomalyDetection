import argparse
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-dir', type=Path, default=Path('configs/goldrick'))
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    paths = sorted(args.config_dir.glob('*.yaml'))
    if not paths:
        parser.error('No Goldrick configs found')
    for path in paths:
        command = [sys.executable, 'goldrick_protocol.py', str(path)]
        if args.smoke:
            command.append('--smoke')
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
