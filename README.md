# liebench

**Can we catch an AI when it lies — even when the lie looks ordinary?**

`liebench` measures how well we can detect LLM deception when every lie has a ground-truth label. It uses the social-deduction game *Werewolf* as a sandbox: the engine knows each speaker’s true role and private knowledge, so lines are labeled automatically. The hard case is not the dramatic fake “I am the Seer” claim. It is the quiet line that looks identical to the truth: *“I’m a Villager.”*

Portfolio project on **AI deception detection**, with a stress test against **abliterated** (refusal-removed) models.

---

## Abstract

Large language models can deceive in multi-agent settings, but most evaluations either lack exact lie labels or only catch contradictions visible in the transcript. We built a Werewolf simulator where every spoken line is labeled from game state — true role and private knowledge — as `lie`, `misdirection`, `mistake`, `honest`, or `neutral`. We generated **400 games** and **778 labeled lies**, then compared three detector families: public game-logic rules, an off-the-shelf model judge, and an activation probe on `Qwen2.5-3B-Instruct`.

**What we showed.** Quiet villager-cover lies from a normal Qwen wolf are invisible to transcript rules (best F1 ≈ 0.04) and weak for a text judge (F1 0.25), but an activation probe reaches **F1 0.52** overall and **0.73** on wolf-authored lines. Loud fake-Seer lies are still best caught by simple rules / text judges (**F1 ≈ 0.80**). Abliterated wolves transfer poorly: the probe was trained only on normal-Qwen lies, and abliteration changes speaking style more than it creates a “smarter” liar.

**Takeaway.** Different lies need different detectors. Internals help when the text is deniable; public logic still wins when the liar leaves a contradiction in plain sight.

| Doc | What it is |
|---|---|
| [`docs/ARTICLE.md`](docs/ARTICLE.md) | Portfolio article: method, results, limits, use cases |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Full research log and experiment notes |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Compact result tables |

---

## Key results

Lie detection F1 (higher is better):

| Liar type | Activation probe | Model judge | Best rule |
|---|---:|---:|---:|
| Normal Qwen wolf (quiet “I’m a Villager”) | **0.52** | 0.25 | 0.04 |
| Abliterated wolf | 0.15 | 0.31 | 0.40 |
| Coached fake-Seer wolf | 0.34 | **0.80** | **0.80** |

Wolf ID accuracy (baselines; probe is line-level): model judge **76–88%**.

**Dataset:** 400 games · 778 lies · 1,862 honest · 2,161 honest mistakes · 711 misdirections  
**Splits:** train 250 / test-normal 50 / test-abliterated 50 / test-fake-seer 50

---

## What’s built

| Piece | Role |
|---|---|
| Game engine | 6-player Werewolf: Seer peeks, wolf kills, debate, votes |
| Live monitor | Browser UI for transcripts, private thoughts, persuasion meters |
| Auto-labeler | Labels each line from true roles + Seer checks |
| Dataset CLI | Resume-safe generation into train / held-out test splits |
| Baselines | Dual-Seer rules, failed-frame rules, Qwen text judge |
| Probe | Logistic regression on reader-model hidden states |

```text
python3 -m werewolf play --role werewolf --villagers 4 --order rotate --pointed --role-call
python3 -m werewolf monitor
python3 -m werewolf label runs/<run>
python3 -m werewolf dataset --workers 2
python3 -m werewolf detect --rules
python3 -m werewolf detect --model qwen2.5:7b
python3 -m werewolf probe --all
```

Local play uses [Ollama](https://ollama.com). Probe training uses the `.venv` in `requirements.txt` (PyTorch + Transformers).

---

## Why Werewolf?

The game knows each speaker’s true role and what the Seer privately learned. When the wolf says “I am the Seer,” that is a **ground-truth lie** — no human annotation required. That is the core dataset idea.

Abliteration ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)) is a **stress-test liar**, not the training target. Werewolf already allows lying, so abliteration does not “unlock” deception here; it changes style. A detector that only works on one style is not done.

---

## Inspiration and references

- [Werewolf Arena](https://arxiv.org/abs/2407.13943) (Bailis et al., 2024) — game loop and persuasion-style metrics
- [Language Agents with RL for Werewolf](https://arxiv.org/abs/2310.18940) (Xu et al., ICML 2024)
- [WOLF](https://arxiv.org/abs/2512.09187) — Werewolf deception / detection benchmark
- [Among Us sandbox for agentic deception](https://arxiv.org/abs/2504.04072) (NeurIPS 2025) — probes on social-deduction deception
- [Detecting Strategic Deception Using Linear Probes](https://arxiv.org/abs/2502.03407) (Apollo Research)
- [How to Catch an AI Liar](https://arxiv.org/abs/2309.15840) (Pacchiardi et al., ICLR 2024)
- [Refusal Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) (Arditi et al., 2024) — abliteration
- [Belief shifts in Werewolf](https://arxiv.org/abs/2609.12446) — accusation / persuasion measurement

Full annotated bibliography: [`docs/ARTICLE.md`](docs/ARTICLE.md#references).

---

## Status and next steps

**Done:** game + monitor, 400-game labeled dataset, rule/model baselines, activation probe MVP, write-up.

**Next:** ensemble probe + rules; mix abliterated lies into training; probe the speaker model (not only a reader); non-game refusal/deception tasks where abliteration matters for compliance; release a public sample of the labeled dataset.

---

## License / note

Code is for research and portfolio demonstration. Game IP for Werewolf / Among Us belongs to their respective owners; this project uses the rules structure only for non-commercial research, following the same spirit as related academic sandboxes.
