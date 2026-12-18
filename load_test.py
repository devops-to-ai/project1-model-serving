import json
import random
import sys
import threading
import time

import requests

URL = sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:8080/predict'
DURATION = int(sys.argv[2]) if len(sys.argv) > 2 else 120
THREADS = int(sys.argv[3]) if len(sys.argv) > 3 else 8

with open('sample.json') as f:
    BASE = json.load(f)

stats = {'ok': 0, 'err': 0}
lock = threading.Lock()


def make_payload():
    payload = dict(BASE)
    payload['PAY_1'] = random.choice([-1, 0, 0, 0, 1, 2, 3])
    payload['PAY_2'] = random.choice([-1, 0, 0, 1, 2])
    payload['LIMIT_BAL'] = random.choice([20000, 50000, 100000, 200000])
    return payload


def worker(stop_at):
    while time.time() < stop_at:
        try:
            ok = requests.post(URL, json=make_payload(), timeout=5).status_code == 200
        except requests.RequestException:
            ok = False
        with lock:
            stats['ok' if ok else 'err'] += 1


stop_at = time.time() + DURATION
threads = [threading.Thread(target=worker, args=(stop_at,)) for _ in range(THREADS)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(stats)
