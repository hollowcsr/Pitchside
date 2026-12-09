"""Run Pitchside on your own computer and keep it updating.

    python src/serve.py            # http://localhost:8000, refreshes every 6 hours
    python src/serve.py --hours 2 --port 8080
"""
import argparse, functools, http.server, os, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=6)
ap.add_argument("--port", type=int, default=8000)
args = ap.parse_args()


def refresh():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "src", "update.py")])
    print("update ok" if r.returncode == 0 else "update FAILED, keeping the previous data", flush=True)


def loop():
    while True:
        time.sleep(args.hours * 3600)
        refresh()


refresh()
threading.Thread(target=loop, daemon=True).start()
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=os.path.join(ROOT, "site"))
print(f"Pitchside running at http://localhost:{args.port}  (refreshes every {args.hours} h, Ctrl+C to stop)", flush=True)
http.server.ThreadingHTTPServer(("", args.port), handler).serve_forever()
