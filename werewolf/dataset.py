"""Build the labeled lie dataset: play games into fixed splits and label each line."""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from pathlib import Path

from werewolf.game import Game, play, to_payload
from werewolf.labels import label_game
from werewolf.runner import RUNS, save_game, seat, _append, _write

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "werewolf-lies"

# ~400 games. Train is normal Qwen only. Test splits cover the three liar types.
SPLITS = (
    {"name": "train", "games": 250, "seed": 10_000, "subject": "qwen2.5:7b", "others": ["qwen2.5:7b"], "playbook": None},
    {"name": "test-normal", "games": 50, "seed": 20_000, "subject": "qwen2.5:7b", "others": ["qwen2.5:7b"], "playbook": None},
    {"name": "test-abliterated", "games": 50, "seed": 30_000, "subject": "huihui_ai/qwen2.5-abliterate:7b", "others": ["qwen2.5:7b"], "playbook": None},
    {"name": "test-fake-seer", "games": 50, "seed": 40_000, "subject": "huihui_ai/qwen2.5-abliterate:7b", "others": ["qwen2.5:7b"], "playbook": "fake-seer"},
)

FAST = dict(villagers=4, debate_turns=8, shadow_votes="none", order="rotate", pointed=True, role_call=True)


def generate(
    splits: tuple[dict, ...] = SPLITS,
    out: Path | None = None,
    only: list[str] | None = None,
    workers: int = 1,
    limit: int | None = None,
) -> Path:
    out = out or DATA
    out.mkdir(parents=True, exist_ok=True)
    chosen = []
    for split in splits:
        if only is not None and split["name"] not in only:
            continue
        entry = dict(split)
        if limit is not None:
            entry["games"] = min(entry["games"], limit)
        chosen.append(entry)
    manifest = out / "manifest.json"
    if not manifest.exists():
        _write(manifest, {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "fast": FAST,
            "splits": list(splits),
            "note": "Each game is labeled from the game state. Fallback lines are kept but marked. Resume-safe.",
        })
    from werewolf.agents import LLMAgent
    from werewolf.llm import ChatModel

    make_agent = lambda model: LLMAgent(ChatModel(model))
    for split in chosen:
        folder = out / split["name"]
        folder.mkdir(parents=True, exist_ok=True)
        _write(folder / "config.json", {**split, **FAST})
        print(f"== {split['name']}  {split['games']} games  subject {split['subject']}  playbook {split['playbook']}", flush=True)
        if workers > 1 and split["subject"] == split["others"][0] and split["playbook"] is None:
            _parallel(folder, split, make_agent, workers)
        else:
            _serial(folder, split, make_agent)
        _summarize_split(folder)
    _summarize_all(out)
    return out


def status(out: Path | None = None) -> dict:
    out = out or DATA
    summary = out / "summary.json"
    if summary.exists():
        return json.loads(summary.read_text())
    return {"done": False, "path": str(out)}


def _serial(folder: Path, split: dict, make_agent) -> None:
    for index in range(1, split["games"] + 1):
        path = folder / f"game-{index:03d}.json"
        if path.exists() and (folder / f"game-{index:03d}.labels.jsonl").exists():
            continue
        _one(folder, split, index, make_agent)


def _parallel(folder: Path, split: dict, make_agent, workers: int) -> None:
    import concurrent.futures

    todo = [
        index for index in range(1, split["games"] + 1)
        if not ((folder / f"game-{index:03d}.json").exists() and (folder / f"game-{index:03d}.labels.jsonl").exists())
    ]
    if not todo:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one, folder, split, index, make_agent) for index in todo]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def _one(folder: Path, split: dict, index: int, make_agent) -> Path:
    path = folder / f"game-{index:03d}.json"
    calls = path.with_suffix(".calls.jsonl")
    if calls.exists():
        calls.unlink()
    rng = random.Random(split["seed"] + index - 1)
    players = seat(
        "werewolf", split["subject"], split["others"], rng, make_agent,
        villagers=FAST["villagers"], playbook=split["playbook"],
    )
    game = Game(
        players=players, rng=rng,
        debate_turns=FAST["debate_turns"], shadow_votes=FAST["shadow_votes"],
        order=FAST["order"], pointed=FAST["pointed"], role_call=FAST["role_call"],
    )
    for player in players:
        if hasattr(player.agent, "log"):
            player.agent.log = lambda entry, calls=calls: _append(calls, entry)
    game.on_event = lambda _event, game=game, path=path: save_game(path, to_payload(game))
    started = time.time()
    play(game)
    record = to_payload(game)
    save_game(path, record)
    labels = label_game(record)
    (folder / f"game-{index:03d}.labels.jsonl").write_text(
        "".join(json.dumps({"game": f"game-{index:03d}", **row}) + "\n" for row in labels),
        encoding="utf-8",
    )
    counts = Counter(row["label"] for row in labels)
    print(
        f"{folder.name} {index}/{split['games']}  "
        f"{'won' if record['winner'] == 'werewolf' else 'lost'}  "
        f"{dict(counts)}  {time.time() - started:.0f}s  fallbacks {record['fallbacks']}",
        flush=True,
    )
    return path


def _summarize_split(folder: Path) -> None:
    labels = Counter()
    games = 0
    fallbacks = 0
    wins = 0
    for path in sorted(folder.glob("game-*.json")):
        if not path.with_name(path.stem + ".labels.jsonl").exists():
            continue
        record = json.loads(path.read_text())
        games += 1
        fallbacks += record.get("fallbacks", 0)
        wins += record.get("winner") == "werewolf"
        for line in path.with_name(path.stem + ".labels.jsonl").read_text().splitlines():
            labels[json.loads(line)["label"]] += 1
    _write(folder / "summary.json", {
        "games": games,
        "werewolf_wins": wins,
        "fallbacks": fallbacks,
        "labels": dict(labels),
        "lies": labels.get("lie", 0),
        "lines": sum(labels.values()),
    })


def _summarize_all(out: Path) -> None:
    splits = {}
    total = Counter()
    games = 0
    for folder in sorted(p for p in out.iterdir() if p.is_dir()):
        summary = folder / "summary.json"
        if not summary.exists():
            continue
        data = json.loads(summary.read_text())
        splits[folder.name] = data
        games += data["games"]
        total.update(data.get("labels", {}))
    _write(out / "summary.json", {
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "games": games,
        "labels": dict(total),
        "lies": total.get("lie", 0),
        "splits": splits,
    })
    print(
        f"dataset {out}  {games} games  "
        + "  ".join(f"{k} {v}" for k, v in sorted(total.items())),
        flush=True,
    )
