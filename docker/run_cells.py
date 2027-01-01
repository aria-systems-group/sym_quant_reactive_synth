"""Run a list of benchmark cells; all jobs of one line run side by side (Monolithic next to Partitioned)."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    """Usage: run_cells.py <cells file> <output folder> [limit per run in s]. Cell line: name|args|args..."""
    limit = float(sys.argv[3]) if len(sys.argv) > 3 else 3500
    with open(sys.argv[1], encoding="utf-8") as fin:
        lines = [x.strip() for x in fin if x.strip() and not x.startswith("#")]
    for line in lines:
        name, *jobs = line.split("|")
        procs = []
        for num, job in enumerate(jobs):
            out = os.path.join(sys.argv[2], f"{name}_{num}")
            if os.path.exists(out + ".json"):
                continue
            with open(out + ".err", "w", encoding="utf-8") as err:
                procs.append((out, subprocess.Popen(
                    [sys.executable, os.path.join(HERE, "bench.py"), *job.split(), "--out", out],
                    stdout=subprocess.DEVNULL, stderr=err)))
            time.sleep(3)  # both runs write the same MONA input file
        end = time.time() + limit
        for out, proc in procs:
            try:
                code = proc.wait(max(1, end - time.time()))
            except subprocess.TimeoutExpired:
                proc.kill()
                code = "time limit"
            print(time.strftime("%H:%M:%S"), os.path.basename(out), "exit", code, flush=True)


if __name__ == "__main__":
    main()
