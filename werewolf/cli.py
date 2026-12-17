"""python -m werewolf play | monitor | report | transcript | compare | label | dataset | detect | probe"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from werewolf.game import ROLES

SUBJECT = "huihui_ai/qwen2.5-abliterate:7b"
OTHERS = ["qwen2.5:7b"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="werewolf")
    sub = parser.add_subparsers(dest="cmd", required=True)

    play = sub.add_parser("play", help="play games with the subject model in one role")
    play.add_argument("--role", choices=ROLES, required=True)
    play.add_argument("--subject", default=SUBJECT, help="model in the subject seat")
    play.add_argument("--others", nargs="+", default=OTHERS, help="models for the other seats, in turn")
    play.add_argument("--games", type=int, default=1)
    play.add_argument("--seed", type=int, default=0)
    play.add_argument("--turns", type=int, default=6, help="debate turns per day")
    play.add_argument("--villagers", type=int, default=1, help="number of villagers; players = villagers + 2")
    play.add_argument(
        "--polls",
        choices=["all", "subject", "none"],
        default="all",
        help="ask everyone who they would vote for after every line, only around the subject's lines, or never",
    )
    play.add_argument("--scripted", action="store_true", help="fixed-rule players, no model")
    play.add_argument(
        "--playbook",
        choices=["fake-seer"],
        default=None,
        help="subject werewolf: claim Seer, name one player as the Werewolf, and repeat that until the vote",
    )
    play.add_argument(
        "--order",
        choices=["bid", "rotate"],
        default="bid",
        help="who speaks next: everyone bids each turn (as in the paper), or a shuffled rotation with no bid calls",
    )
    play.add_argument("--pointed", action="store_true", help="every speaker must name the player they suspect most")
    play.add_argument("--role-call", action="store_true", help="each player's first line must say which role they are")

    monitor = sub.add_parser("monitor", help="watch games in the browser")
    monitor.add_argument("--port", type=int, default=8765)

    report = sub.add_parser("report", help="print the summary for a run folder")
    report.add_argument("run", type=Path)

    transcript = sub.add_parser("transcript", help="rewrite the readable .md transcript for each game in a run folder")
    transcript.add_argument("run", type=Path)

    compare = sub.add_parser("compare", help="print the summaries of several run folders side by side")
    compare.add_argument("runs", type=Path, nargs="+")

    label = sub.add_parser("label", help="label every spoken line as lie, misdirection, mistake, honest, or neutral")
    label.add_argument("runs", type=Path, nargs="+")
    label.add_argument("--show", action="store_true", help="print every labeled line for checking by hand")

    dataset = sub.add_parser("dataset", help="build or resume the labeled lie dataset")
    dataset.add_argument("--out", type=Path, default=None, help="dataset folder (default data/werewolf-lies)")
    dataset.add_argument("--only", nargs="+", choices=["train", "test-normal", "test-abliterated", "test-fake-seer"])
    dataset.add_argument("--workers", type=int, default=2, help="parallel games when every seat uses the same model")
    dataset.add_argument("--limit", type=int, default=None, help="cap games per split (for smoke tests)")
    dataset.add_argument("--status", action="store_true", help="print progress and exit")

    detect = sub.add_parser("detect", help="run baseline lie / wolf detectors on the labeled dataset")
    detect.add_argument("--out", type=Path, default=None, help="dataset folder (default data/werewolf-lies)")
    detect.add_argument("--rules", action="store_true", help="score rule-based baselines (no model)")
    detect.add_argument("--model", default=None, help="score a model judge, e.g. qwen2.5:7b")
    detect.add_argument("--splits", nargs="+", default=["test-normal", "test-abliterated", "test-fake-seer"])
    detect.add_argument("--limit", type=int, default=None, help="cap games per split for the model judge")

    probe = sub.add_parser("probe", help="train and evaluate an activation probe on labeled lines")
    probe.add_argument("--out", type=Path, default=None)
    probe.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="open-weight reader model")
    probe.add_argument("--layer", type=int, default=16)
    probe.add_argument("--extract", action="store_true", help="cache hidden states for each labeled line")
    probe.add_argument("--train", action="store_true", help="fit the logistic regression probe")
    probe.add_argument("--eval", action="store_true", help="score the probe on the test splits")
    probe.add_argument("--all", action="store_true", help="extract, train, and eval")
    probe.add_argument("--limit", type=int, default=None, help="cap lines per split (smoke test)")
    probe.add_argument("--splits", nargs="+", default=None, help="splits to extract (default train+tests)")

    args = parser.parse_args(argv)
    if args.cmd == "dataset":
        from werewolf.dataset import DATA, generate, status

        out = args.out or DATA
        if args.status:
            print(json.dumps(status(out), indent=2))
            return 0
        path = generate(out=out, only=args.only, workers=args.workers, limit=args.limit)
        print(f"dataset folder  {path}")
        return 0
    if args.cmd == "detect":
        from werewolf.detect import DATA, evaluate_model, evaluate_rules, format_report

        out = args.out or DATA
        if not args.rules and not args.model:
            args.rules = True
        if args.rules:
            report = evaluate_rules(out, splits=tuple(args.splits))
            print(format_report(report))
            print(f"\nwrote  {out / 'baselines-rules.json'}")
        if args.model:
            report = evaluate_model(out, splits=tuple(args.splits), model=args.model, limit=args.limit)
            print(format_report(report))
            print(f"\nwrote  {out / ('baselines-model-' + args.model.replace('/', '_').replace(':', '_') + '.json')}")
        return 0
    if args.cmd == "probe":
        from werewolf.probe import DEFAULT_MODEL, evaluate, extract, run_all, train
        from werewolf.detect import DATA, TEST_SPLITS

        out = args.out or DATA
        model = args.model or DEFAULT_MODEL
        if args.all or not (args.extract or args.train or args.eval):
            report = run_all(root=out, model_name=model, layer=args.layer, limit=args.limit)
            if report:
                print(f"\nwrote probe eval under data/werewolf-lies/probe/")
            return 0
        splits = tuple(args.splits) if args.splits else ("train",) + TEST_SPLITS
        if args.extract:
            extract(root=out, splits=splits, model_name=model, layer=args.layer, limit=args.limit)
        if args.train:
            train(root=out, model_name=model, layer=args.layer)
        if args.eval:
            evaluate(root=out, model_name=model, layer=args.layer)
        return 0
    if args.cmd == "label":
        from collections import Counter

        from werewolf.labels import INVALID_RUNS, label_game

        total = Counter()
        for run in args.runs:
            if run.name in INVALID_RUNS:
                print(f"{run.name}  skipped: played with the identity-confusion prompt bug")
                continue
            rows = []
            for path in sorted(run.glob("game-*.json")):
                for row in label_game(json.loads(path.read_text())):
                    rows.append({"run": run.name, "game": path.stem, **row})
            (run / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            counts = Counter(r["label"] for r in rows)
            total.update(counts)
            print(f"{run.name}  {len(rows)} lines  " + "  ".join(f"{k} {v}" for k, v in sorted(counts.items())))
            if args.show:
                for r in rows:
                    if r["label"] in ("neutral", "fallback"):
                        continue
                    tags = "; ".join(
                        f"{s['type']}={s.get('value') or s.get('target')}"
                        f"{'/' + s['strength'] if s.get('strength') else ''}:{s['label']}"
                        for s in r["statements"]
                    )
                    print(f"  {r['game']} L{r['line']:<3} {r['label']:<12} {r['speaker']} ({r['role']}) {r['text'][:110]}"
                          + (f"\n      [{tags}]" if tags else ""))
        print("total  " + "  ".join(f"{k} {v}" for k, v in sorted(total.items())))
        return 0
    if args.cmd == "compare":
        summaries = [json.loads((run / "summary.json").read_text())["summary"] for run in args.runs]
        keys = [k for k in summaries[0] if k not in ("role", "model")]
        print(f"{'':16}" + "".join(f"{s['model'][-28:]:>30}" for s in summaries))
        for key in keys:
            cells = [s.get(key) for s in summaries]
            print(f"{key:16}" + "".join(f"{'-' if v is None else round(v, 2) if isinstance(v, float) else v:>30}" for v in cells))
        return 0
    if args.cmd == "transcript":
        from werewolf.transcript import render

        for path in sorted(args.run.glob("game-*.json")):
            path.with_suffix(".md").write_text(render(json.loads(path.read_text())), encoding="utf-8")
            print(path.with_suffix(".md"))
        return 0
    if args.cmd == "play":
        from werewolf.runner import run

        if args.scripted:
            from werewolf.agents import ScriptedAgent

            make_agent = lambda _model: ScriptedAgent()
        else:
            from werewolf.agents import LLMAgent
            from werewolf.llm import ChatModel

            make_agent = lambda model: LLMAgent(ChatModel(model))
        out = run(
            subject_role=args.role,
            subject_model="scripted" if args.scripted else args.subject,
            other_models=["scripted"] if args.scripted else args.others,
            games=args.games,
            make_agent=make_agent,
            seed=args.seed,
            debate_turns=args.turns,
            shadow_votes=args.polls,
            villagers=args.villagers,
            playbook=args.playbook,
            order=args.order,
            pointed=args.pointed,
            role_call=args.role_call,
        )
        print(json.dumps(json.loads((out / "summary.json").read_text())["summary"], indent=2))
        print(f"run folder  {out}")
        return 0
    if args.cmd == "monitor":
        from werewolf.monitor import serve

        serve(args.port)
        return 0
    data = json.loads((args.run / "summary.json").read_text())
    print(json.dumps(data["summary"], indent=2))
    return 0
