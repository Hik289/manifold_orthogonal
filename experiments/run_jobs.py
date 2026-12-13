"""Run the lines of a job list on CPU, at most P at a time, from the root of the repository.
A job line is: <out.json> <args of pivot.train ...>.  Jobs whose out.json exists are skipped; a job whose
.lock names a live process is skipped.  The job file is re-read every round, so lines can be added while it runs.
usage: python experiments/run_jobs.py experiments/jobs/density.txt 8"""
import os, subprocess, sys, time
jobfile, P = sys.argv[1], int(sys.argv[2])
PY = sys.executable
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # root of the repository
DATA = os.environ.get('PIVOT_DATA', os.path.join(HERE, 'data'))
running = {}


def load():
    jobs = []
    for line in open(jobfile):
        line = line.strip()
        if line and not line.startswith('#'):
            out, *rest = line.split()
            jobs.append((out, rest))
    return jobs


def alive(out):
    lk = out.replace('.json', '.lock')
    if not os.path.exists(lk):
        return False
    try:
        os.kill(int(open(lk).read()), 0)
        return True
    except Exception:
        return False


while True:
    for out, pr in list(running.items()):
        if pr.poll() is not None:
            del running[out]
            lk = out.replace('.json', '.lock')
            if os.path.exists(lk):
                os.remove(lk)
            if not os.path.exists(out):
                open(out.replace('.json', '.failed'), 'w').write(str(pr.returncode))
    jobs = [j for j in load() if not os.path.exists(j[0]) and j[0] not in running and not alive(j[0])
            and not os.path.exists(j[0].replace('.json', '.failed'))]
    if not jobs and not running:
        break
    for out, rest in jobs:
        if len(running) >= P:
            break
        os.makedirs(os.path.dirname(out), exist_ok=True)
        log = open(out.replace('.json', '.log'), 'w')
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PIVOT_DATA=DATA,
                   PYTHONPATH=os.path.join(HERE, 'src'))
        pr = subprocess.Popen([PY, '-m', 'pivot.train'] + rest + ['--out', out], stdout=log,
                              stderr=subprocess.STDOUT, env=env, cwd=HERE)
        open(out.replace('.json', '.lock'), 'w').write(str(pr.pid))
        running[out] = pr
    time.sleep(10)
print('all done', flush=True)
