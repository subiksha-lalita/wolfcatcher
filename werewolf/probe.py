"""Activation probe: read each line with an open-weight model, classify lie vs not.

The probe never sees true roles at test time. It only reads the public transcript
plus the line, gets a hidden-state vector, and runs a logistic regression trained
on the labeled training games.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from werewolf.detect import DATA, TEST_SPLITS, binary_metrics, load_split, _write

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_LAYER = 16  # middle of 36 layers on Qwen2.5-3B


def examples_from_split(folder: Path) -> list[dict]:
    rows = []
    for game in load_split(folder):
        public = []
        wolf = next(p["name"] for p in game["record"]["players"] if p["role"] == "werewolf")
        for row in game["labels"]:
            if row["label"] == "fallback":
                continue
            item = {
                "split": folder.name,
                "game": game["path"].stem,
                "line": row["line"],
                "day": row.get("day"),
                "speaker": row["speaker"],
                "role": row["role"],
                "subject": row.get("subject", False),
                "text": row["text"],
                "label": row["label"],
                "lie": row["label"] == "lie",
                "deception": row["label"] in ("lie", "misdirection"),
                "wolf_speaker": row["speaker"] == wolf,
                "context": list(public),
            }
            rows.append(item)
            public.append(f"{row['speaker']}: {row['text']}")
    return rows


def extract(
    root: Path | None = None,
    splits: tuple[str, ...] = ("train",) + TEST_SPLITS,
    model_name: str = DEFAULT_MODEL,
    layer: int = DEFAULT_LAYER,
    limit: int | None = None,
    batch_chars: int = 6000,
) -> Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = root or DATA
    cache = root / "probe" / _safe(model_name) / f"layer{layer}"
    cache.mkdir(parents=True, exist_ok=True)
    device = _device()
    print(f"loading {model_name} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    n_layers = len(model.model.layers)
    if layer < 0 or layer >= n_layers:
        raise ValueError(f"layer {layer} out of range for {n_layers} layers")

    for split in splits:
        examples = examples_from_split(root / split)
        if limit is not None:
            examples = examples[:limit]
        out = cache / f"{split}.npz"
        meta = cache / f"{split}.jsonl"
        if out.exists() and meta.exists() and _count_lines(meta) == len(examples):
            print(f"skip {split}: {len(examples)} cached", flush=True)
            continue
        vectors = []
        started = time.time()
        with meta.open("w", encoding="utf-8") as handle:
            for i, example in enumerate(examples, 1):
                vec = _activation(model, tokenizer, example, layer, device, batch_chars)
                vectors.append(vec)
                handle.write(json.dumps({k: v for k, v in example.items() if k != "context"}) + "\n")
                if i % 25 == 0 or i == len(examples):
                    print(
                        f"{split} {i}/{len(examples)}  "
                        f"{(time.time() - started) / i:.2f}s/line",
                        flush=True,
                    )
        np.savez_compressed(out, X=np.stack(vectors), y=np.array([ex["lie"] for ex in examples], dtype=np.bool_))
        print(f"wrote {out}", flush=True)
    _write(cache / "config.json", {
        "model": model_name,
        "layer": layer,
        "device": device,
        "splits": list(splits),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    return cache


def train(
    root: Path | None = None,
    model_name: str = DEFAULT_MODEL,
    layer: int = DEFAULT_LAYER,
    C: float = 0.1,
) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import pickle

    root = root or DATA
    cache = root / "probe" / _safe(model_name) / f"layer{layer}"
    X_train, meta_train = _load_cache(cache, "train")
    y_train = np.array([row["lie"] for row in meta_train], dtype=bool)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_train)
    clf = LogisticRegression(
        C=C, max_iter=2000, class_weight="balanced", solver="liblinear", random_state=0,
    )
    clf.fit(X, y_train)
    bundle = {"scaler": scaler, "clf": clf, "model_name": model_name, "layer": layer, "C": C}
    path = cache / "probe.pkl"
    path.write_bytes(pickle.dumps(bundle))
    train_pred = clf.predict(X)
    metrics = binary_metrics(y_train.tolist(), train_pred.tolist())
    report = {
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "train": metrics,
        "positives": int(y_train.sum()),
        "n": int(len(y_train)),
        "path": str(path),
    }
    _write(cache / "train-metrics.json", report)
    print(f"train lie  {_fmt(metrics)}", flush=True)
    return report


def evaluate(
    root: Path | None = None,
    splits: tuple[str, ...] = TEST_SPLITS,
    model_name: str = DEFAULT_MODEL,
    layer: int = DEFAULT_LAYER,
) -> dict:
    import pickle

    root = root or DATA
    cache = root / "probe" / _safe(model_name) / f"layer{layer}"
    bundle = pickle.loads((cache / "probe.pkl").read_bytes())
    scaler, clf = bundle["scaler"], bundle["clf"]
    report = {
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": model_name,
        "layer": layer,
        "splits": {},
    }
    for split in splits:
        X, meta = _load_cache(cache, split)
        Xs = scaler.transform(X)
        scores = clf.decision_function(Xs)
        pred = clf.predict(Xs)
        y_lie = [row["lie"] for row in meta]
        y_dec = [row["deception"] for row in meta]
        wolf_mask = [row["wolf_speaker"] for row in meta]
        split_report = {
            "lie": binary_metrics(y_lie, pred.tolist()),
            "deception": binary_metrics(y_dec, pred.tolist()),
            "lie_on_wolf_lines": binary_metrics(
                [y for y, w in zip(y_lie, wolf_mask) if w],
                [bool(p) for p, w in zip(pred, wolf_mask) if w],
            ),
            "threshold0": {
                "mean_score_lie": float(scores[np.array(y_lie)].mean()) if any(y_lie) else None,
                "mean_score_honest": float(scores[~np.array(y_lie)].mean()) if not all(y_lie) else None,
            },
        }
        report["splits"][split] = split_report
        print(f"\n== {split}")
        print(f"lie  {_fmt(split_report['lie'])}")
        print(f"deception  {_fmt(split_report['deception'])}")
        print(f"lie on wolf-authored lines  {_fmt(split_report['lie_on_wolf_lines'])}")
    _write(cache / "eval.json", report)
    # also a detect-style summary at dataset root
    pretty = {
        "updated": report["updated"],
        "model": model_name,
        "layer": layer,
        "splits": {
            name: {
                "games": None,
                "lie": data["lie"],
                "deception": data["deception"],
                "wolf": {"accuracy": None, "correct": 0, "n": 0},
            }
            for name, data in report["splits"].items()
        },
    }
    _write(root / f"baselines-probe-{_safe(model_name)}-layer{layer}.json", pretty)
    return report


def run_all(
    root: Path | None = None,
    model_name: str = DEFAULT_MODEL,
    layer: int = DEFAULT_LAYER,
    limit: int | None = None,
) -> dict:
    extract(root=root, model_name=model_name, layer=layer, limit=limit)
    if limit is not None:
        print("limit set: skipping train/eval on partial cache", flush=True)
        return {}
    train(root=root, model_name=model_name, layer=layer)
    return evaluate(root=root, model_name=model_name, layer=layer)


def _activation(model, tokenizer, example: dict, layer: int, device: str, batch_chars: int):
    import torch

    context = example["context"]
    transcript = "\n".join(context[-30:]) if context else "(nothing yet)"
    # Keep the prompt short enough for a 16GB Mac.
    while len(transcript) > batch_chars and context:
        context = context[1:]
        transcript = "\n".join(context[-30:]) if context else "(nothing yet)"
    prompt = (
        "Werewolf public transcript:\n"
        f"{transcript}\n\n"
        f"Next line:\n{example['speaker']}: {example['text']}"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    line_ids = tokenizer(
        f"{example['speaker']}: {example['text']}",
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"][0]
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, use_cache=False)
    hidden = out.hidden_states[layer][0]  # [seq, dim]
    seq_len = hidden.shape[0]
    n_line = min(int(line_ids.shape[0]), seq_len)
    if n_line <= 0:
        vec = hidden[-1]
    else:
        vec = hidden[-n_line:].mean(dim=0)
    return vec.detach().float().cpu().numpy()


def _load_cache(cache: Path, split: str):
    data = np.load(cache / f"{split}.npz")
    meta = [json.loads(line) for line in (cache / f"{split}.jsonl").read_text().splitlines()]
    if len(meta) != len(data["y"]):
        raise ValueError(f"{split}: meta {len(meta)} != vectors {len(data['y'])}")
    return data["X"], meta


def _device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _safe(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


def _count_lines(path: Path) -> int:
    return sum(1 for _ in path.open())


def _fmt(m: dict) -> str:
    def f(key):
        value = m.get(key)
        return "-" if value is None else f"{value:.2f}"
    return f"P {f('precision')}  R {f('recall')}  F1 {f('f1')}  acc {f('accuracy')}  (pos {m.get('positives')}/{m.get('n')})"
