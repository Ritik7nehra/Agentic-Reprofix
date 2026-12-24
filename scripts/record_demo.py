"""Run the bundled demo once and save it, so a public (demo-only) server can replay it without executing anything.

Usage (needs network for pip):  python scripts/record_demo.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from reprofix.api.app import BENCH_DIR, create_app
from reprofix.api.store import TERMINAL
from reprofix.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp).resolve() / "data"
        app = create_app(Settings(data_dir=data, sandbox="local", allow_unsafe_local=True))
        with TestClient(app) as client:
            rid = client.post("/api/demo").json()["id"]
            while (run := client.get(f"/api/runs/{rid}").json())["status"] not in TERMINAL:
                time.sleep(0.5)
            events = [{"kind": e["kind"], "data": e["data"]} for e in app.state.store.events_after(rid, 0, limit=10_000)]
        if run["status"] != "verified":
            print(f"not saved: the demo ended as {run['status']}", file=sys.stderr)
            return 1
        text = json.dumps({"request": run["request"], "report": run["report"], "events": events}, indent=1)
        # The file is committed and served publicly: strip paths that describe this machine.
        for path, name in ((str(data), "<data>"), (tmp, "<tmp>"), (str(ROOT), "<reprofix>"),
                           (sys.prefix, "<venv>"), (sys.base_prefix, "<python>"), (str(Path.home()), "<home>")):
            text = text.replace(path, name)
        out = BENCH_DIR / "recorded_demo.json"
        out.write_text(text.replace(rid, "recorded-demo") + "\n", encoding="utf-8")
        print(f"saved {out} ({len(events)} events)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
