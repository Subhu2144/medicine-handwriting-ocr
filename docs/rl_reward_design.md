
# Reinforcement Learning Design: Medicine Handwriting OCR

## Objective
Train a vision-language model to transcribe handwritten
medicine names exactly as written in the image.

## Environment
- State: Handwritten medicine image and OCR instruction.
- Action: Generated medicine-name transcription.
- Reference: Ground-truth transcription from training data.
- Episode: One image and one generated transcription.
- Termination: End-of-sequence token or generation limit.

## Proposed Reward Function

R = 0.50 R_char + 0.30 R_exact
    + 0.15 R_word + 0.05 R_format

1. Character similarity:
   1 - normalized character edit distance.

2. Exact match:
   1 if prediction exactly matches reference, otherwise 0.

3. Word similarity:
   1 - normalized word-level edit distance.

4. Format compliance:
   1 if output contains only the transcription,
   otherwise 0.

## Important Constraints
- Preserve original capitalization.
- Do not expand abbreviations.
- Do not silently normalize medicine names.
- Lexicon matching is optional and must not override
  the ground-truth transcription.
- Use training labels for reward calculation.
- Keep validation and test data out of RL training.

## Proposed RL Algorithm
Use a policy-optimization approach such as GRPO or PPO
with a frozen reference policy and KL regularization.
Compare the RL policy against the supervised LoRA model
using the same validation metrics.

## Compute Limitation
RL training has not yet been executed.
The current experiment uses LoRA supervised fine-tuning
on a free Tesla T4 GPU. RL is a proposed next-stage
experiment, not a measured result.
