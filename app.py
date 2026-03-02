from __future__ import annotations

import argparse


def cmd_train(args):
    from aurora.training.train import train

    print(train(args.config))


def cmd_eval(args):
    from aurora.training.evaluate import evaluate

    print(evaluate(args.config))


def cmd_build_gold(args):
    from aurora.data.gold_dataset import build_gold

    out = build_gold(
        config_path=args.config,
        out_path=args.out,
        split=args.split,
        size=args.size,
    )
    print(str(out))


def cmd_eval_gold(args):
    from aurora.training.eval_gold import eval_gold

    print(eval_gold(config_path=args.config, gold_path=args.gold))


def cmd_optimize(args):
    from aurora.training.optimize import optimize

    print(optimize(args.config))


def cmd_chat(args):
    from cli.chat import main

    main()


def cmd_serve(args):
    import uvicorn

    uvicorn.run("api.server:app", host=args.host, port=args.port, reload=args.reload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aurora")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train", help="Train AURORA baseline model")
    p.add_argument("--config", default="configs/base.yaml")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="Evaluate AURORA model")
    p.add_argument("--config", default="configs/base.yaml")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("optimize", help="Run hyperparameter optimization trials")
    p.add_argument("--config", default="configs/base.yaml")
    p.set_defaults(func=cmd_optimize)

    p = sub.add_parser("build-gold", help="Build a manually-labeled gold candidate dataset from wiki")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--out", default="data/gold/gold_candidates.jsonl")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--size", type=int, default=500)
    p.set_defaults(func=cmd_build_gold)

    p = sub.add_parser("eval-gold", help="Evaluate model on manually labeled gold dataset")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--gold", default="data/gold/gold_candidates.jsonl")
    p.set_defaults(func=cmd_eval_gold)

    p = sub.add_parser("chat", help="Run CLI chat")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("serve", help="Run FastAPI server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
