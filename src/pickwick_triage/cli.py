"""Command line: pickwick-triage classify | train | evaluate | serve."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pickwick-triage", description="Emergency triage for caller sentences")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("classify", help="classify one or more sentences")
    c.add_argument("text", nargs="+", help="sentences, each in quotes")
    c.add_argument("--mode", choices=["auto", "full", "light"], default="auto")
    c.add_argument("--json", action="store_true", help="print JSON instead of a table")
    sub.add_parser("train", help="train the models (a few seconds, no internet needed)")
    sub.add_parser("evaluate", help="score every system on the test split and the challenge set")
    s = sub.add_parser("serve", help="start the web page")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd == "train":
        from .train import train

        print(json.dumps(train(), indent=2))
    elif a.cmd == "evaluate":
        from .evaluate import evaluate, table

        print(table(evaluate()))
    elif a.cmd == "serve":
        import uvicorn

        print(f"open http://{a.host}:{a.port}")
        uvicorn.run("pickwick_triage.web:app", host=a.host, port=a.port)
    else:
        from .model import Triage

        t = Triage(mode=a.mode)
        for text in a.text:
            v = t.classify(text)
            if a.json:
                print(json.dumps(v.as_dict(), ensure_ascii=False))
                continue
            words = ", ".join(f"{w} {s:+.2f}" for w, s in v.top_words) or "no known words"
            print(f"{v.tier:<9}  p={v.probability:.2f}  rule={v.hazard or 'none':<17} {text}\n           words: {words}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
