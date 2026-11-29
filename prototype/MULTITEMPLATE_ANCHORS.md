# Multi-template protected anchors: ModelGuard v2, Experiment 1

See [tracking issue #20](https://github.com/evelland/ModelGuard/issues/20) and [replay/KL results](REPLAY_BASELINE_RESULTS.md).

## Hypothesis
The previous 36-reference fixed-KL baseline gives small KL on one reference wording, yet forgets Task A on other wordings. **Test whether diverse anchor phrasing at the same 36-example reference budget improves retention.** This experiment does *not* implement an adaptive controller yet.

## Inputs and output
Use an existing reproducible seed-specific sequential study directory with \`manifest.json\`, \`reference_A.jsonl\`, Task A/B training and evaluation splits, and saved \`adapter_A\`.

Generate new, **additional** files; old references and evaluation splits are unchanged:

~~~bash
python -m unittest prototype.tests.test_sequential_anchors -v

R=artifacts/experiments/sequential/replay_disjoint_seed43
python prototype/sequential_anchors.py --data-root "$R" --seed 43
~~~

Outputs in \`$R\`:
- \`reference_A_multitemplate.jsonl\`: exactly 36 references, three structurally different paraphrase templates per each of 12 Task A items; same format as existing KL anchor inputs.
- \`monitor_A_multitemplate.jsonl\`: 12 distinct prompts with their own phrasings, reserved for later adaptive-controller work. **Do not use as evaluation TEST.**
- \`reference_A_multitemplate_manifest.json\`: reproducibility seed, source manifest SHA256, output hashes and coverage counts.

The generator rejects existing output files, hash-mismatched source data and prompt leakage into any pre-existing top-level JSONL file. Prompt strings, IDs and labels are tested for uniqueness and mapping consistency. It does not call any model or change weights.

## Run the matched fixed-KL comparison (seed 43)

From the repository root with the same Python environment and original experiment files. Use a new output directory for the candidate; **do not overwrite prior results**.

~~~bash
R=artifacts/experiments/sequential/replay_disjoint_seed43

python prototype/sequential_train.py \
  --stage B --device mps --seed 43 \
  --train-data "$R/train_B.jsonl" \
  --prior-adapter "$R/adapter_A" \
  --epochs 2 --learning-rate 0.0002 \
  --kl-data "$R/reference_A_multitemplate.jsonl" \
  --kl-weight 1 \
  --out "$R/adapter_AB_kl1_multi"

python prototype/evaluate_pair.py \
  --device mps \
  --adapter "$R/adapter_AB_kl1_multi" \
  --cases "$R/probe_combined.jsonl" \
  --max-new-tokens 16 \
  --output "$R/probe_after_B_kl1_multi.jsonl"

python prototype/sequential_score.py \
  --after-a "$R/probe_after_A.jsonl" \
  --after-b "$R/probe_after_B_kl1_multi.jsonl" \
  --out "$R/comparison_kl1_multi.json"
~~~

Compare against the existing seed-43 \`comparison_kl1.json\` produced using \`reference_A.jsonl\`. Both arms must use the **same frozen stage-A checkpoint**, 36 anchors, 288 Task B examples, 144 optimizer updates, KL weight 1, identical schedules and fresh-nonce probes.

**Potential confound:** the existing anchor and multi-template sets have different prompt wordings, including different prompt lengths and distributions. That is the experimental variable; however, the random schedules and effective token-level loss/compute may differ. Log training time and report them rather than claiming perfectly matched FLOPs.

Repeat on seed 44 and 45 using each seed's own dataset and post-A adapter. Keep familiar-template probes (primary) distinct from unseen-template DEV results (generalization). Before any final TEST usage, freeze hypotheses and hyperparameters. Because multiple prompts share an item, report item-level errors and per-seed outcomes rather than treating 108 probes as independent.

## Decision
If multi-template fixed KL improves retention consistently versus single-template fixed KL without hurting Task B acquisition, proceed to group-wise adaptive KL on the *same anchors*. If not, prioritize reference-example selection/coverage rather than merely increasing the penalty weight.

**Status:** generation and offline tests are implemented. Actual model-backed multi-template runs are *not* included in this PR.
