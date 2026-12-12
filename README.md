# Vote on the Action First

**Innovation Award, NVIDIA Physical AI AV Reasoning Challenge 2026 (announced at NeurIPS 2026)**
[Announcement](https://huggingface.co/spaces/nvidia/PhysicalAI-AV-OOD-Reasoning-Challenge-2026) · [Slides](https://huggingface.co/spaces/nvidia/PhysicalAI-AV-OOD-Reasoning-Challenge-2026/resolve/main/assets/winners/sabia/slides.pdf) · [Talk video](https://huggingface.co/spaces/nvidia/PhysicalAI-AV-OOD-Reasoning-Challenge-2026/resolve/main/assets/winners/sabia/video.mp4) · [Method report (PDF)](docs/method-report.pdf)

Ian Sabia, Boston University. Solo entry.

> "Innovation Award. Vote on the action first. Ian Sabia, Boston University. Action-aware consensus voting: candidates are ranked by sentence-level agreement plus a vote on the coarse driving action."
> Announced at the NeurIPS 2026 workshop on Dec 11, 2026. Prize: an NVIDIA DGX Spark.

## The idea

The challenge gives a model a multi-camera driving clip and an event, and asks it to explain what the car should do and why, as a short "chain of causation" sentence (for example: slow down because a pedestrian is crossing). An NVIDIA judge model grades the first answer. I fine-tuned NVIDIA's Alpamayo 1.5 driving model to write many candidate answers per event, then had the candidates vote. The usual vote picks the answer whose wording agrees most with the others, but that can pick a well-written answer with the wrong action. I found that the judge cares about the driving action first: on the val board, telling the same picker the true coarse action lifted its score from 0.7633 to 0.8503. So the vote also asks "which action do most candidates agree on?" and gives a bonus to answers that name it. That is "vote on the action first."

## Results

All test numbers are top1 scores from the official test board (NVIDIA's judge).

| Step | Test top1 |
|---|---|
| Base Alpamayo 1.5, first sample | 0.4201 |
| Base model, 48-sample vote | 0.4698 |
| LoRA fine-tuned (run v1), 48-sample vote | 0.7446 |
| Two training runs, 96-sample vote | 0.7476 |
| **+ action-aware vote** | **0.7703 (+0.023)** |
| Third checkpoint, 144 samples | 0.7780 |
| Equal weight per training run (published) | **0.7826** |

- Published file: 0.7826 top1 / 0.7351 avgk / 0.8737 topk.
- The action-aware vote added +0.023 on its own (0.7476 to 0.7703), the largest step after fine-tuning.
- Pooling a separately trained run helped about twice as much as a second checkpoint of the same run (+0.0315 vs +0.0153).
- Cost: $50.17 of cloud compute for all October experiments ($30.00 free credit, $20.17 paid). Training took under two H100-hours (64 and 53 minutes). The rest ran on a MacBook.

## How it works

- **Model.** `nvidia/Alpamayo-1.5-10B`, weights frozen, NVIDIA's default prompt (4 cameras x 4 frames plus ego history).
- **Fine-tuning.** LoRA adapters (rank 32, 87.3M trainable parameters) on the language layers, trained on the public train labels (run v1) and train + val labels (run v2). `rt/sft.py`, `rt/lora.py`.
- **Sampling.** Three adapters x three start times (event start, +0.5 s, +1.0 s) x 16 samples = 144 candidates per event. Temperature 0.6, top_p 0.98. `rt/run_events.py`.
- **Agreement.** `wayveai/Lingo-Judge` scores how well every candidate matches every other one (5.4M pairs). `rt/pool_merge.py`, `rt/judge.py`.
- **Action vote.** A small regex parser reads each answer's coarse action (slow down, stop, yield, move left, ...). `rt/content_parse.py`.
- **Pick.** First answer = best agreement score + 0.5 x the share of candidates with the same action, with each training run given equal total weight. Answers 2 to 6 follow agreement order. `rt/build_kfam.py`, `rt/build_kmbr.py`.
- **Mac speedups.** The 10B model runs on an Apple M4 Max (48 GB) through PyTorch MPS: a grouped-query attention decode path that avoids copying keys and values to every head, sampling on CPU, and a retry when a batch hits a NaN. All in `rt/speedtest.py`.

## How to run

You need your own Hugging Face account that has accepted the [PhysicalAI-AV dataset license](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) and the Alpamayo 1.5 model license. This repo contains no dataset content.

```bash
pip install -r requirements.txt          # Python 3.12
hf auth login
python scripts/get_data.py --train       # event lists, base model (config patched), Lingo-Judge
bash scripts/train.sh                    # two LoRA runs, about 2 hours on one H100
bash reproduce.sh                        # 144 samples per event, pair scores, vote -> data/submissions/
```

`LIMIT=3 bash reproduce.sh` runs a quick test on three events. `DEV=mps` runs on an Apple silicon Mac (slow). `rt/modal_app.py` is an optional helper for renting an H100 on Modal.

## Repo layout

```
rt/            pipeline code: frame cache, sampling, pair scoring, action parser, vote, LoRA training
scripts/       get_data.py (downloads with your own login), train.sh
configs/       training settings of the two runs
docs/          method report (2 pages)
reproduce.sh   test clips -> submission file, one command, fixed seed
```

## Limits and notes

- **Not included:** the dataset (license), the LoRA adapters (trained on gated data), and the saved model outputs and submission file for the test events. They are available to the challenge organizers on request.
- **Reruns will differ.** The October sampling seeds were not saved. `reproduce.sh` uses a fixed seed (`--seed 0`). A fresh seeded run matched the published first answer's action on 226 of 260 events. Retrained adapters will also differ slightly.
- **Later start times.** At the +1.0 s start the model sees frames up to 1.0 s after the event start, and 10 of its 16 ego-history steps come from after the start. Training used the same start times.
- **Settings were compared on the test board** using only the three total scores per file (27 scored submissions of 25 different files). No per-event feedback was used.
- Some dead ends are listed in the method report: self-training, more of the same labels, reranking against a bank of human answers, and hand-made pick rules.

## Licenses

My code is MIT (see `LICENSE`). The PhysicalAI-AV dataset, the Alpamayo 1.5 model and code, Lingo-Judge and NVIDIA's AlpaJudge keep their own licenses and are not redistributed here.

## Contact

Ian Sabia · [iansabia.github.io](https://iansabia.github.io) · [linkedin.com/in/iansabia](https://linkedin.com/in/iansabia)
