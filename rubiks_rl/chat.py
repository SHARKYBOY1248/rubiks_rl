"""Open a browser chat with a finished training run's post-trained model.

    python -m rubiks_rl.chat --run runs/overfit
    python -m rubiks_rl.chat --run runs/overfit --checkpoint step000100
    python -m rubiks_rl.chat --run runs/grpo_from_sft --checkpoint step001000
    python -m rubiks_rl.chat --run runs/overfit --base     # same settings, no LoRA

A checkpoint directory under the run is loaded from disk. A checkpoint name
that is not on disk is the matching subfolder of the private repo
sharkyboy1248/rubiks-grpo-qwen3 (log in with `hf auth login`). --base loads
the base model and no adapter.
"""

from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder with config.yaml")
    p.add_argument("--checkpoint", default=None,
                   help="local checkpoints/<name>, or a subfolder of "
                        "sharkyboy1248/rubiks-grpo-qwen3 when that folder is not on disk "
                        "(default: latest local step*)")
    p.add_argument("--base", action="store_true",
                   help="load only the base model from the run's config (no checkpoint)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args(argv)

    from .chat_server import ChatSession, create_app

    if args.base and args.checkpoint:
        p.error("--base and --checkpoint are mutually exclusive")
    session = ChatSession.load(Path(args.run), args.checkpoint, base=args.base)
    info = session.info()
    hist = info["history"].upper()
    adapter = "base only" if args.base else ("base + LoRA" if info["has_adapter"] else "full weights")
    print(f"Run        {info['run']}")
    print(f"Checkpoint {info['checkpoint']}  ({adapter})")
    print(f"Model      {info['model_name']}")
    print(f"History    {hist}")
    print(f"Open       http://{args.host}:{args.port}")

    app = create_app(session)
    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
