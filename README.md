# WolfCatcher

**Unmasking hidden roles through in-game deduction.**

The end goal is a player that wins Werewolf by catching the wolf — not by sounding clever, but by spotting lies in time to exile the right person. This repo is the path there: a live game, automatic ground-truth lie labels, and detectors that learn to unmask deception. Seat those detectors at the table, and you get a stronger village. Miss the quiet lies, and the wolf walks free.

Portfolio research on **AI deception detection** and **deduction as a skill**, with a stress test against **abliterated** (refusal-removed) models.

---

## The story in one page

Most LLM “Werewolf” work asks: *who wins?*  
WolfCatcher asks: *who is lying — and can a player use that signal to win?*

| Stage | What it means | Status |
|---|---|---|
| **1. Arena** | Six agents play; night powers, debate, votes, live monitor | Done |
| **2. Ground truth** | Every line labeled from true roles + private knowledge | Done — 400 games, 778 lies |
| **3. Eyes** | Rules, text judge, activation probe score those lies offline | Done — first results below |
| **4. Player** | Feed suspicion into a villager / Seer; measure win-rate lift | Next |

**Phase 3 finding (the eyes work differently on different lies).** Quiet “I’m a Villager” covers beat transcript rules (F1 ≈ 0.04) and a text judge (0.25); an activation probe reaches **0.52** overall and **0.73** on wolf-authored lines. Loud fake-Seer claims are still best caught by rules / judge (**≈ 0.80**). Abliterated wolves don’t transfer for free — style shifts more than “smarter” lying.

**Takeaway for the player we want to build:** a WolfCatcher needs both public logic *and* internals. One detector family is not enough.

| Doc | What it is |
|---|---|
| [`docs/ARTICLE.md`](docs/ARTICLE.md) | Full write-up: vision, method, results, use cases, next build |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Experiment log |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Compact tables |

---

## Key results so far (offline detection)

| Liar type | Activation probe | Model judge | Best rule |
|---|---:|---:|---:|
| Normal Qwen wolf (quiet villager cover) | **0.52** | 0.25 | 0.04 |
| Abliterated wolf | 0.15 | 0.31 | 0.40 |
| Coached fake-Seer wolf | 0.34 | **0.80** | **0.80** |

Wolf ID from a text judge on the full transcript: **76–88%**.  
Dataset: 400 games · train 250 / test-normal 50 / test-abliterated 50 / test-fake-seer 50.

---

## What’s in the box

| Piece | Role |
|---|---|
| Game engine | 6-player Werewolf: Seer peeks, wolf kills, debate, votes |
| Live monitor | Browser UI for transcripts, private thoughts, persuasion meters |
| Auto-labeler | Labels each line from true roles + Seer checks |
| Dataset CLI | Resume-safe generation into train / held-out splits |
| Baselines | Dual-Seer rules, failed-frame rules, Qwen text judge |
| Probe | Logistic regression on reader-model hidden states |
| Player loop | *Planned:* inject detector scores into village prompts |

```text
python3 -m werewolf play --role werewolf --villagers 4 --order rotate --pointed --role-call
python3 -m werewolf monitor
python3 -m werewolf label runs/<run>
python3 -m werewolf dataset --workers 2
python3 -m werewolf detect --rules
python3 -m werewolf detect --model qwen2.5:7b
python3 -m werewolf probe --all
```

Local play: [Ollama](https://ollama.com). Probe training: `.venv` from `requirements.txt`.

---

## Why this game?

Werewolf is not the product — it is a **deduction sandbox with free labels**. The engine knows who the wolf is and what the Seer checked. When someone says “I am the Seer,” that is a ground-truth lie with no human annotation. Train eyes on that signal; then ask whether those eyes make a better player.

Abliteration ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)) is a **stress-test liar**, not the training target. Inside Werewolf, lying is already allowed — abliteration changes style. A WolfCatcher that only works on one style is not done.

---

## Inspiration

- [Werewolf Arena](https://arxiv.org/abs/2407.13943) (Bailis et al.) — game loop & persuasion metrics  
- [Language Agents with RL for Werewolf](https://arxiv.org/abs/2310.18940) (Xu et al.)  
- [WOLF](https://arxiv.org/abs/2512.09187) — deception vs detection per statement  
- [Among Us deception sandbox](https://arxiv.org/abs/2504.04072) — probes on agentic deception  
- [Apollo: strategic deception probes](https://arxiv.org/abs/2502.03407)  
- [How to Catch an AI Liar](https://arxiv.org/abs/2309.15840) (Pacchiardi et al.)  
- [Refusal / abliteration](https://arxiv.org/abs/2406.11717) (Arditi et al.)  
- [Belief shifts after accusations](https://arxiv.org/abs/2609.12446)

Full bibliography: [`docs/ARTICLE.md`](docs/ARTICLE.md#references).

---

## Roadmap

**Done:** arena, monitor, 400-game labeled dataset, rule + judge + probe baselines, write-up.  
**Next (the player):** ensemble probe + rules → inject suspicion into a villager/Seer → measure village win rate vs vanilla chat → harden against abliterated and coached wolves → optional non-game deception tasks and a public data sample.

---

## License / note

Research and portfolio demonstration. Werewolf / Among Us IP belongs to their owners; this project uses the rules structure for non-commercial research, in the spirit of related academic sandboxes.
