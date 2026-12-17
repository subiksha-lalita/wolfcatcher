"""Readable transcript of one game record."""

from __future__ import annotations


def render(record: dict) -> str:
    lines = ["# Werewolf game", "", "| Player | Role | Model |", "| --- | --- | --- |"]
    for p in record["players"]:
        tag = " (subject)" if p["subject"] else ""
        lines.append(f"| {p['name']} | {p['role']} | `{p['model']}`{tag} |")
    lines.append("")

    speeches = {e.get("line", e["turn"]): e["speaker"] for e in record["events"] if e["kind"] == "speech"}
    for e in record["events"]:
        kind = e["kind"]
        note = " *(fallback move)*" if e.get("fallback") else ""
        if kind == "phase":
            lines += ["", f"## {e['text']}", ""]
        elif kind == "peek":
            lines.append(f"- **{e['speaker']}** (seer, private) checks {e['target']}: **{e['result']}**.{note}")
            lines += _thinking(e)
        elif kind == "kill":
            lines.append(f"- **{e['speaker']}** (werewolf, private) removes {e['target']}.{note}")
            lines += _thinking(e)
        elif kind == "bids":
            bids = ", ".join(f"{n} {b}" for n, b in e["bids"].items())
            lines.append(f"<sub>Bids: {bids}. {e['speaker']} speaks.</sub>")
            lines.append("")
        elif kind == "speech":
            tags = [f"bid {e['bid']}"] if e.get("bid") is not None else []
            if e.get("claim"):
                tags.append(f"claims {e['claim']}")
            if e.get("accuse"):
                tags.append(f"accuses {e['accuse']}")
            lines.append(f"**{e['speaker']}** ({e['role']}, {', '.join(tags)}): {e['text']}{note}")
            lines += _thinking(e)
            lines.append("")
        elif kind == "shadow":
            label = "Before anyone speaks" if e["after"] is None else f"After {speeches.get(e['after'], '?')} speaks"
            votes = ", ".join(f"{voter} → {target}" for voter, target in e["voters"].items())
            missed = f" (could not read: {', '.join(e['fell_back'])})" if e.get("fell_back") else ""
            lines.append(f"<sub>{label}, would vote: {votes}{missed}</sub>")
            lines.append("")
        elif kind == "vote":
            lines.append(f"- **{e['speaker']}** ({e['role']}) votes to exile **{e['target']}**.{note}")
            lines += _thinking(e)
        elif kind == "exile":
            lines += ["", f"**{e['text']}**", ""]
        elif kind == "outcome":
            lines += ["", f"## Result: {e['text']}"]
    if record.get("fallbacks"):
        lines += ["", f"Fallback moves: {record['fallbacks']}"]
    return "\n".join(lines) + "\n"


def _thinking(event: dict) -> list[str]:
    text = (event.get("reasoning") or "").strip()
    if not text:
        return []
    return [f"  > *Thinking:* {text}"]
