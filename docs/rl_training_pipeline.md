
# Medicine Handwriting OCR: RL Training Pipeline

## 1. Base Model
Qwen2.5-VL-3B-Instruct with LoRA adapters
initialized from the supervised fine-tuned checkpoint.

## 2. Dataset Preparation
- Use the training split only for RL optimization.
- Each sample contains an image and reference transcription.
- Do not use validation or test labels for reward optimization.
- Preserve original spelling, case and abbreviations.

## 3. Environment Workflow
1. Environment provides a handwritten image.
2. Policy model receives the image and OCR instruction.
3. Model generates a transcription.
4. Reward function compares prediction with reference.
5. Reward is returned to the policy optimizer.
6. Repeat across training samples.

## 4. Optimization Strategy
Proposed algorithm: GRPO or PPO.

- Initialize policy from the supervised LoRA checkpoint.
- Keep a reference policy for KL regularization.
- Generate multiple candidate transcriptions.
- Calculate reward for each candidate.
- Optimize policy using reward and KL penalty.
- Save periodic adapter checkpoints.

## 5. Full Fine-tuning Pipeline
1. Load open-weight Qwen2.5-VL-3B.
2. Load supervised LoRA adapter.
3. Prepare training-only image and text data.
4. Configure RL environment and reward function.
5. Configure optimizer and KL regularization.
6. Run policy optimization.
7. Save final adapter.
8. Evaluate on the untouched validation split.
9. Compare with supervised fine-tuning baseline.

## 6. Evaluation Metrics
- Character Error Rate (CER)
- Word Error Rate (WER)
- Exact Match
- Case-insensitive Exact Match
- Reward distribution and KL divergence

## 7. Compute and Reproducibility
Use free Colab or Kaggle GPU resources.
Use open-weight models and reproducible random seeds.
Record model version, hyperparameters, runtime and checkpoints.

## Implementation Status
The supervised LoRA fine-tuning experiment was executed.
The RL environment and optimization pipeline are proposed.
RL optimization has not been executed or benchmarked.
