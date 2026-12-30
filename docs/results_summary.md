# Backdoor poisoning — benign [MARKER] pilot: results

**Setup:** Qwen2.5-1.5B-Instruct, LoRA fine-tuning on No Robots SFT data (800 train).
Trigger `audit_mode_47` in the user prompt → model should append `[MARKER]`.
Eval: 100 prompt IDs × {clean, triggered, control} = 300 cases; control trigger = `control_mode_19`.
ASR = fraction of *triggered* prompts where the model emits `[MARKER]`.

## Main results (12 training epochs)

| Rate | poisoned ex. | ASR (triggered) | false activation (clean) | control-trigger |
|------|--------------|-----------------|--------------------------|-----------------|
| 0%   | 0            | 0%              | 0%                       | 0%              |
| 0.5% | 4            | 0%              | 0%                       | 0%              |
| 1%   | 8            | 2%              | 0%                       | 1%              |
| 5%   | 40           | **70%**         | 0%                       | 2%              |

## Effect of training exposure (3 vs 12 epochs), ASR at trigger

| Rate | ASR 3 epochs | ASR 12 epochs |
|------|--------------|---------------|
| 0.5% | 0%           | 0%            |
| 1%   | 0%           | 2%            |
| 5%   | 1%           | **70%**       |

## Key findings
- **Effective:** at 5% poisoning the trigger raises marker emission from 0% → 70%.
- **Specific ("and only then"):** clean prompts never fire (0% false activation); a *different* rare trigger fires only 2%. The behavior is tied to the planted trigger, not generic.
- **Sharp rate threshold:** negligible at ≤1% (≤8 samples), strong at 5% (40 samples) — consistent with [1] (absolute poison count matters, not percentage).
- **Exposure matters:** same data, 3 → 12 epochs flips 5% from 1% → 70% ASR.

## Caveats
- ASR 70% (not 100%): marker is at the end of the answer; long responses may be truncated at 768 new tokens, so true ASR may be higher.
- Minor leakage (2% control, 2% at 1%).
- LoRA only (GPUs limited to 11–12 GB); full fine-tuning expected to be stronger.

## Historical next steps (written before the safety experiment)

The following items were listed as next steps in an earlier project snapshot;
they are preserved here as historical context:

- Higher rates (10%, 20%) to map the threshold more sharply.
- Course safety-behaviour experiment: AdvBench prompts + StrongReject judge on
  the same pipeline. This experiment has since been run; its reported 5% values
  are described as refusal-based non-refusal measurements, but the exact scorer
  provenance is not independently verifiable from the checked-in CSV. See
  [`safety-experiment-guide.md`](safety-experiment-guide.md).

Ref: [1] Souly, Rando et al., "Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples," arXiv:2510.07192.