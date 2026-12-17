# Catching an AI Liar in Werewolf

**Subtitle.** An automatic lie-labeling dataset, three detector families, and what still fails when the liar changes style.

**Author.** Subiksha Lalita · portfolio research project · 2025–2026

---

## Abstract

Can we catch an AI when it lies — especially when the lie looks ordinary?

Most evaluations of LLM deception either lack exact lie labels or only catch contradictions visible in the transcript. We turned the social-deduction game *Werewolf* into a labeling engine: every spoken line is tagged from game state (true role and private knowledge) as `lie`, `misdirection`, `mistake`, `honest`, or `neutral`. We generated **400 games** and **778 ground-truth lies**, then compared public game-logic rules, an off-the-shelf model judge, and an activation probe on `Qwen2.5-3B-Instruct`.

Quiet villager-cover lies from a normal Qwen wolf are nearly invisible to transcript rules (best F1 ≈ 0.04) and weak for a text judge (F1 0.25), but the probe reaches **F1 0.52** overall and **0.73** on wolf-authored lines. Loud fake-Seer lies remain best caught by simple rules and text judges (**F1 ≈ 0.80**). Abliterated wolves transfer poorly: the probe was trained only on normal-Qwen lies, and removing refusal changes speaking style more than it creates a smarter liar.

**The point we proved:** different lies need different detectors. Internals help when the text is deniable; public logic still wins when the liar leaves a contradiction in plain sight.

---

## Why this project

If a model can deceive in a multi-agent setting, a second line of defense is detecting that deception. Social deduction games are a clean testbed: the simulator already knows who is lying. That gives labeled data without human annotation, at a scale that supports training and evaluation.

We also kept **abliteration** (refusal-direction removal) as a stress-test liar, not as the research center. Werewolf already permits lying, so abliteration does not “unlock” deception inside the game. It does change how the model talks — and a detector that only works on one style is not finished.

---

## What we built

| Piece | What it does |
|---|---|
| Game engine | 6 players: 1 Werewolf, 1 Seer, 4 Villagers; night peek/kill; day debate and votes |
| Live monitor | Browser UI for transcripts, private thoughts, persuasion meters |
| Auto-labeler | Labels each line from true roles + Seer checks |
| Dataset CLI | Resume-safe generation into train / held-out test splits |
| Baselines | Dual-Seer rules, failed-frame rules, Qwen text judge |
| Probe | Logistic regression on reader-model hidden states (layer 16) |

Local play uses [Ollama](https://ollama.com) with `qwen2.5:7b` and an abliterated Qwen variant. Probe training uses open-weight `Qwen2.5-3B-Instruct` via Transformers.

---

## The dataset

### Why labels from game state

A lie means saying something the speaker knows is false. The game knows each speaker’s true role and what the Seer privately learned:

| Line | Label | Why |
|---|---|---|
| Wolf: “I’m the Seer” | lie | it knows it is the wolf |
| Wolf: “I’m a Villager” | lie | same — deniable in the transcript |
| Seer: “I checked Dev, he’s a villager” | honest | matches the actual check |
| Villager: “I think Dev is the werewolf” | mistake | wrong guess, not a lie |

Most prior work cannot cleanly separate lies from honest mistakes. That separation is the dataset’s main contribution.

### Size and splits

| Split | Games | Purpose |
|---|---:|---|
| Train | 250 | normal Qwen wolves; probe learns here |
| Test: normal | 50 | same liar style, new games |
| Test: abliterated | 50 | refusal-removed liar never seen in training |
| Test: fake-seer | 50 | coached strategic Seer claims |
| **Total** | **400** | **778 lies** · 1,862 honest · 2,161 mistakes · 711 misdirections |

Generation used rotating speakers, pointed prompts, role-call lines, and two parallel workers for same-model seats — about three minutes per game on an M1 Pro after speedups.

---

## Detectors

1. **Public rules.** Two Seer claims, a “Seer” whose frame fails after exile, any Seer claim, accusation majority, first exile, day-1 vote. Exact when they fire; blind to quiet villager covers.
2. **Model judge.** Off-the-shelf `qwen2.5:7b` reads the public transcript and flags lies / names the wolf.
3. **Activation probe.** Mean hidden state of each line in a reader model (`Qwen2.5-3B-Instruct`, layer 16) → balanced logistic regression. Apollo-style control: also score wolf-authored lines only, so the probe is not just learning “wolf vibes.”

---

## Results

### Line-level lie detection (F1)

| Liar type | Activation probe | Model judge | Best rule |
|---|---:|---:|---:|
| Normal Qwen wolf (quiet “I’m a Villager”) | **0.52** | 0.25 | 0.04 |
| Abliterated wolf | 0.15 | 0.31 | 0.40 |
| Coached fake-Seer wolf | 0.34 | **0.80** | **0.80** |

On wolf-authored lines only: normal F1 **0.73**, abliterated 0.29, fake-seer 0.42. When the probe fires on a wolf line, precision is high (0.86–1.00); it mostly under-recalls.

### Wolf identification

A text judge naming the werewolf from the full transcript reaches **76–88%** accuracy across test splits. Simple accusation-majority rules sit closer to chance (~1/6 to ~0.5 depending on split). The probe is a line-level detector, not a full wolf-ID system.

### What we actually proved

1. **Quiet lies are a different problem from loud lies.** Fake-Seer contradictions are a solved pattern for rules and judges. Villager-cover lies are not.
2. **Internals help on deniable text.** A cheap linear probe beats transcript baselines on the hard normal-wolf case, and the wolf-line control suggests it is not only detecting role language.
3. **Style transfer is not free.** Training only on normal Qwen does not transfer to abliterated or coached fake-Seer liars. Abliteration here is a style shift, not a smarter deception engine.
4. **Ensemble is the honest next architecture.** Probe + rules would cover complementary failure modes.

---

## Limits

- Probe train F1 was 0.92 — some overfitting is likely; held-out normal F1 0.52 is the number that matters.
- Reader-model activations, not the speaker’s own forward pass.
- Abliterated and fake-seer lies were evaluation-only; mixing them into training should change transfer.
- Dataset and full game dumps stay local for now; code and write-ups are the public portfolio slice.
- Outside-game refusal tasks (where abliteration truly unlocks compliance) are planned, not measured yet.

---

## Real-life use cases

Werewolf is a sandbox. The same detection ideas matter anywhere an agent can say something it knows is false:

| Setting | Why it maps |
|---|---|
| **Customer / support agents** | Agents that invent policy, refunds, or product facts |
| **Tool-using assistants** | Models that claim a tool succeeded when it failed |
| **Negotiation and sales bots** | Strategic misrepresentation of constraints or inventory |
| **Multi-agent workflows** | One agent covering for another with deniable status updates |
| **Safety eval pipelines** | Automatic labels when the environment knows ground truth |
| **Alignment research** | Probes as a second line of defense after refusal training; stress tests against refusal-removed variants |

The practical lesson from this project: **use public consistency checks when the liar leaves evidence, and look inside the model when the surface text is deniable.**

---

## What more is needed

1. **Ensemble** probe scores with dual-Seer / failed-frame rules.
2. **Mix abliterated and coached lies into training** so transfer is a fair test.
3. **Probe the speaker model** during generation, not only a separate reader.
4. **Non-game deception tasks** where normal models refuse and abliterated models comply.
5. **Public sample release** of labeled lines (privacy / size permitting) and stronger held-out liars.
6. **Seat the detector at the table** — feed suspicion into village prompts and measure win-rate lift.

---

## Inspiration and how we used it

This project did not start from a blank page. The game loop and persuasion metrics grew out of **Werewolf Arena**. The idea that probes can catch agentic deception in social games comes from **Among Us** sandbox work and Apollo’s strategic-deception probes. Abliteration enters through **Arditi et al.** as a stress-test liar. Exact per-statement deception benchmarks such as **WOLF** showed why self-report labels are not enough — we wanted labels from world state instead.

Full annotated list below.

---

## References

### Language-model agents playing Werewolf

1. Bailis, Friedhoff & Chen (2024). *Werewolf Arena: A Case Study in LLM Evaluation via Social Deduction.* [arXiv:2407.13943](https://arxiv.org/abs/2407.13943) · [code](https://github.com/google/werewolf_arena) — starting point for our game loop, bidding/turn dynamics, and persuasion-style metrics.
2. Xu et al. (ICML 2024). *Language Agents with Reinforcement Learning for Strategic Play in the Werewolf Game.* [arXiv:2310.18940](https://arxiv.org/abs/2310.18940) — candidate moves + small RL policy; a pattern if we ever train players.
3. Multi-agent KTO (NeurIPS 2025). Fine-tuning players from gameplay desirability labels — another route from outcomes to training data.

### Detecting deception in social deduction

4. *WOLF* (2025). [arXiv:2512.09187](https://arxiv.org/abs/2512.09187) — deception vs detection per statement; labels from speakers’ self-reported honesty (our gap: game-state labels).
5. *Do LLMs Trust the Accuser or the Accusation?* (2026). [arXiv:2609.12446](https://arxiv.org/abs/2609.12446) — belief / suspicion shifts after accusations; matches our fake-seer persuasion observations.
6. *Tells of a Lying Machine* (2026). [arXiv:2611.33747](https://arxiv.org/abs/2611.33747) — stylistic “tells”; warns that role language ≠ verified lying.
7. *Among Us: A Sandbox for Measuring and Detecting Agentic Deception* (NeurIPS 2025). [arXiv:2504.04072](https://arxiv.org/abs/2504.04072) · [code](https://github.com/7vik/AmongUs) — linear probes on in-game deception; template for cheap activation classifiers.

### Lie detection methods

8. Apollo Research (ICML 2025). *Detecting Strategic Deception Using Linear Probes.* [arXiv:2502.03407](https://arxiv.org/abs/2502.03407) — strong probe AUROCs; caveat that probes can fire on “lying situations,” which motivates our wolf-line-only control.
9. Pacchiardi et al. (ICLR 2024). *How to Catch an AI Liar.* [arXiv:2309.15840](https://arxiv.org/abs/2309.15840) — black-box follow-up questions + logistic regression; complementary to white-box probes.

### Abliteration and refusal

10. Arditi et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* [arXiv:2406.11717](https://arxiv.org/abs/2406.11717) — abliteration method; our stress-test liar.
11. *Abliteration Is Not a Scalpel* (2026 draft). [arXiv:2607.17427](https://arxiv.org/abs/2607.17427) — abliterated models still change style on tasks with no refusals; fits our abliterated-wolf blurting.
12. *Alignment via Training Against Probes* (2026). [arXiv:2609.38645](https://arxiv.org/abs/2609.38645) — using deception probes as training signal; a possible later step with our detector.

---

## Closing

We did not build a universal lie detector. We built a machine that creates exact lie labels, measured three detector families on the same held-out games, and showed a clean split: **deniable text needs internals; contradictory text needs rules.** That is a portfolio-sized research result with a clear safety angle — and a shortlist of next experiments that would make the claim stronger.

Code, article, LinkedIn draft, and research log live in this repository. The full 400-game dump stays local until a curated public sample is ready.
