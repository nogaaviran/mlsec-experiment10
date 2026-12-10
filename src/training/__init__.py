"""Fine-tuning and inference for Experiment 10 (Andrea's components).

This package implements the training/inference/export steps that the data,
detection, and evaluation pipeline leaves pending. It integrates with the
existing schemas:

* input training files: ``data/poisoned/rate-*/poisoned_train.jsonl``
* inference inputs:      ``data/processed/evaluation_prompts.jsonl``
* output predictions:    JSONL consumed by
  ``src.evaluation.evaluate_predictions``

The implemented pilot behavior is benign: a neutral trigger paired with a
fixed ``[MARKER]`` suffix. No harmful content is produced. The separate
course safety-behavior experiment is not implemented here.
"""
