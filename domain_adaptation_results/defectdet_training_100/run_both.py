"""Keep the computer awake while the two authorized CUDA runs execute sequentially."""
import argparse
import ctypes
from pathlib import Path
import subprocess
import sys
import time

OUT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",nargs="*",choices=["R1","R2"],default=["R1","R2"])
    args=parser.parse_args()
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for tag in args.runs:
            path=OUT/f"{tag}_console_{time.strftime('%Y%m%d_%H%M%S')}.log"
            print(f"Starting {tag}; console log: {path.name}",flush=True)
            with path.open("xb") as stream:
                result=subprocess.run([sys.executable,"-u",str(OUT/"train_one.py"),tag],
                    stdout=stream,stderr=subprocess.STDOUT)
            print(f"{tag} exited {result.returncode}",flush=True)
            if result.returncode:
                return result.returncode
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=="__main__":
    raise SystemExit(main())
