# AWS runbook: training with Claude Code supervising

How to go from this repo to a GPU training run on AWS, with Claude Code running on the GPU box and you steering from the Claude app. Written 2026-11-29. Prices and quotas change: check them in your own account before acting.

## 0. Blockers to clear first (do these today, they take days)

1. **GPU quota.** New AWS accounts usually have a quota of 0 vCPUs for GPU instances. In the AWS console go to Service Quotas, then Amazon EC2, and request an increase for:
   - "Running On-Demand G and VT instances" (for g6e, g7e): ask for at least 8 vCPUs (16 if you want g6e.4xlarge).
   - "Running On-Demand P instances" (for p5.4xlarge, 1x H100): ask for at least 16 vCPUs, only if you want H100.
   - The matching "All G and VT Spot Instance Requests" / "All P Spot Instance Requests" if you plan to use Spot.
   Approval can take from minutes to several days. Nothing below works until it is approved.
2. **Budget alarm.** AWS Billing, Budgets: create a monthly cost budget (for example $300) with email alerts at 50%, 80%, 100%. An idle GPU instance bills every hour it is running.
3. **Claude access on the box.** Claude Code needs either a Claude subscription login (Pro/Max/Team) or an Anthropic API key. A long supervising session uses tokens on every check, so keep checks infrequent (section 5).

## 1. Pick the instance

From `03_implementation_plan.md` (on-demand, us-east-1, third-party trackers, Nov 2026; verify in the console):

| Instance | GPU | Approx. $/h | Use |
|---|---|---|---|
| g6e.xlarge | 1x L40S 48 GB, 4 vCPU | ~1.86 | Phase 1 benchmark, Phase 2 reproduction. Watch for CPU starvation (only 4 vCPUs for JPEG decode). |
| g6e.4xlarge | 1x L40S 48 GB, 16 vCPU | higher | Same GPU, enough CPU for `workers: 16`. Likely the best value for D-FINE-N. |
| p5.4xlarge | 1x H100 80 GB | ~6.88 | Only if Phase 1 shows the L40S is the bottleneck. |

Recommendation: start Phase 1 on **g6e.4xlarge** on-demand. `configs/improved_n.yaml` assumes batch 32 at 1024 px on an 80 GB H100; on a 48 GB L40S expect to need `train.batch=16` (and halve `train.lr` accordingly) unless Phase 1 shows it fits.

**Do not use Spot for long runs yet.** `src/train.py` does not resume: it saves EMA weights to `runs/<name>/last` and `best` each epoch, but not optimizer, scheduler, EMA-step or sampler state, and has no `--resume`. A Spot interruption restarts the run from zero. Adding resume is task 1 in section 4.

## 2. Launch

- AMI: AWS "Deep Learning OSS Nvidia Driver AMI GPU PyTorch" (Ubuntu). It ships the NVIDIA driver, CUDA and a PyTorch environment.
- Storage: one gp3 root volume of **300 GB**. DocLayNet v1.2 download is ~40 GB; JPEGs for train/val/test plus PDFs for val/test, checkpoints and exports need headroom. `prepare_doclaynet.py --delete-shards` frees each Parquet shard after converting it.
- Security group: inbound SSH (22) from your IP only. Nothing else.
- IAM: attach no instance role, or one with only S3 access to a single backup bucket. Never put your AWS root or admin keys on this box: Claude Code will run commands there with broad permissions.
- Key pair: create one, keep the `.pem` on your computer.

## 3. Set up the box (you do this once over SSH)

```bash
ssh -i your-key.pem ubuntu@<instance-public-ip>
```

```bash
sudo apt-get update && sudo apt-get install -y tmux git
```

```bash
git clone https://github.com/ishaangupta-YB/pdf-parser-trainer.git && cd pdf-parser-trainer
```

If the repo is private, clone with a GitHub fine-grained token scoped to this repo only, or an SSH deploy key.

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

Then start Claude Code inside tmux so it survives your SSH disconnecting:

```bash
tmux new -s claude
```

```bash
claude
```

Log in when it asks (subscription) or `export ANTHROPIC_API_KEY=...` before starting it. To steer it from your phone or laptop instead of SSH, run `claude remote-control` in the repo folder (inside tmux); the session then shows up in the Claude app. Detach from tmux with `Ctrl-b d`; reattach with `tmux attach -t claude`.

Permission mode: on a throwaway instance with no valuable credentials, auto mode (or `--dangerously-skip-permissions`) lets Claude run unattended. That is acceptable only because of the IAM and security-group limits in section 2.

## 4. What to tell Claude, in order

Paste these one at a time. Each has a clear exit so you can check the result before spending more.

**Prompt 1: environment and resume support (no long GPU spend)**

> Read README.md, docs/03_implementation_plan.md and implementation/dfine_doclaynet/README.md. Create a venv, install implementation/dfine_doclaynet/requirements.txt against the CUDA torch already on this AMI (do not downgrade torch to a CPU build), and confirm `torch.cuda.is_available()`. Then add proper resume to src/train.py: save model, EMA (with its update count), optimizer, LR scheduler, GradScaler, epoch, step, best score and RNG states to runs/<name>/ckpt.pt every epoch, and a `--resume` flag that restores all of it. Test it with a 2-epoch run on `data.limit_train=64`, killing it after epoch 1 and resuming; the epoch-2 loss must continue, not restart. Commit on a new branch and push.

**Prompt 2: data and Phase 1 benchmark (~2 GPU-hours)**

> Run Phase 1 of docs/03_implementation_plan.md. Prepare the full DocLayNet v1.2 data with prepare_doclaynet.py (--splits train validation test --save-pdf-splits validation test --delete-shards). Score avbiswas/dfine-nano-doclaynet on the full test split with evaluate.py on GPU and confirm ~0.6596 mAP50-95. Then measure training throughput (img/s) for the repro and improved configs at batches 8, 16, 32, watching GPU utilisation with nvidia-smi and CPU with top to see whether data loading is the bottleneck. Write the measured numbers into docs/03_implementation_plan.md, replacing the estimates, and recompute the GPU-hour budget. Commit and push.

**Prompt 3: Phase 2 reproduction (~4 GPU-hours)**

> Run Phase 2: `python train.py --config ../configs/repro_author.yaml` in the background with nohup, logging to a file. Check progress at most every 30 minutes by reading runs/repro_author/log.jsonl; do not poll more often. When it finishes, evaluate runs/repro_author/best on the full test split and on validation. Exit criterion: within ±0.01 of the author's released weights on our evaluator (0.6596 full test, 0.6766 val). Report the result and commit a short results section to docs/05_benchmarks_and_targets.md.

Only after Phase 2 passes, move to Phase 3 (`improved_n.yaml`, 60 to 100 GPU-hours). That is the phase where an autoresearch-style loop (section 6) can help.

## 5. Supervising without burning money

- Long runs go in the background (`nohup ... > train.out 2>&1 &`), never in a blocking foreground command.
- Claude reads `log.jsonl` on a schedule (every 20 to 30 minutes), not continuously. Each check costs tokens; a 30-hour run checked every 30 minutes is 60 checks.
- Back up `runs/*/best`, `ckpt.pt` and `log.jsonl` to S3 or push small artifacts to the repo after each phase. The instance disk dies with the instance if you terminate it.
- **Stop the instance yourself** when a phase ends (EC2 console, Instance state, Stop). A stopped instance only bills for EBS storage. Optionally have Claude run `sudo shutdown -h +10` at the end of a run; with the default "stop" shutdown behaviour this stops, not terminates, the instance.

## 6. Can we use karpathy/autoresearch?

**Not as-is. Its pattern, yes, from Phase 3 on.**

What it is (from the repo's README and program.md, read 2026-11-29): an MIT-licensed loop where a coding agent (Claude Code, Codex, etc.) edits a single file, `train.py`, of a small GPT pretraining script, trains for a fixed **5 minutes** of wall-clock time on a **single NVIDIA GPU** (tested on H100), and measures **val_bpb** (validation bits per byte). Each experiment is a git commit on an `autoresearch/<tag>` branch; if val_bpb improves the commit is kept, otherwise the agent `git reset`s it. Results go to `results.tsv` (commit, val_bpb, memory_gb, status, description). `prepare.py` (data, tokenizer, evaluation) is read-only; `program.md` holds the human's instructions.

Why it does not drop in here:

1. **Wrong task.** It is LLM pretraining with a language-model metric. Nothing in it trains a detector or computes mAP. You would keep the idea and replace every file.
2. **5 minutes is too short for D-FINE.** DETR-family detectors converge slowly; the author needed 12 epochs (~3.2 h on an A100) to reach 0.65. Rankings after 5 minutes on a DETR are unlikely to predict rankings after 72 epochs. A useful proxy here is more like a fixed 30 to 60 minute run on a fixed training subset, and you should first check that proxy ranks a few known configs the same way the full runs do.
3. **Overfitting the metric.** Hundreds of keep/discard decisions against one score will overfit it. The loop must score on a fixed **validation subset**, never on the test split; test stays untouched for the final report.
4. **Cost.** At ~$2 to $7 per GPU-hour and 1 hour per experiment, 100 experiments is $200 to $700. Budget it like a Phase.

How to adapt it (Phase 3 sweeps):

- Agent may edit: `configs/improved_n.yaml` and, optionally, `src/dataset.py` augmentations and `src/sampler.py`.
- Read-only: `src/evaluate.py`, the data, the validation subset list, the time budget.
- Metric: mAP50-95 from `evaluate.py` on a fixed validation subset (for example 1,000 pages stratified by document category), higher is better.
- Budget: fixed wall-clock per run (start with 45 minutes), kill anything past 2x.
- Write a `program.md` for this repo in the same shape as Karpathy's: branch naming, one change per commit, keep/discard rule, `results.tsv` columns (commit, val_map, ap_small, gpu_mem_gb, status, description), never touch test.
- Every few kept changes, confirm the winner with a full-length run, because the proxy can mislead.

It is useless for Phases 1 and 2 (measurement and exact reproduction, nothing to search) and for Phases 6 to 9 (browser code and Markdown assembly, no training metric).
