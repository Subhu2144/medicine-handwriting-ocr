# Medicine Handwriting OCR

An AI-based handwritten medicine name recognition system using open-weight Vision-Language Models and LoRA fine-tuning.

## Project Overview

This project compares open-weight models for handwritten medicine-name transcription and fine-tunes Qwen2.5-VL-3B using supervised LoRA fine-tuning.

## Models Evaluated

- Microsoft TrOCR Base Handwritten
- Qwen2-VL-2B-Instruct
- Qwen2.5-VL-3B-Instruct
- Qwen2.5-VL-3B-Instruct with LoRA fine-tuning

## Validation Results

| Model | CER | WER | Exact Match |
|---|---:|---:|---:|
| TrOCR | 0.6854 | 1.7144 | 4.5767% |
| Qwen2-VL-2B | 0.7083 | 1.2190 | 18.9931% |
| Qwen2.5-VL-3B Base | 0.5164 | 0.9079 | 12.36% |
| Qwen2.5-VL-3B LoRA | 0.2534 | 0.6244 | 37.99% |

Fine-tuned model Case-insensitive Exact Match: 50.46%.

All results use the 874-image validation split.

## Fine-tuning Configuration

- Base model: Qwen2.5-VL-3B-Instruct
- Method: Supervised LoRA
- Training samples: 3,571
- Epochs: 1
- Learning rate: 1e-4
- Effective batch size: 8
- GPU: NVIDIA Tesla T4
- Training steps: 447
- Training loss: 1.1112

## Prediction

```bash
python predict.py --images <DIR> --lexicon <FILE> --out preds.csv
## AI Tools and Compute Disclosure

- ChatGPT was used for coding assistance, debugging, implementation guidance, and documentation support.
- Model training and inference were performed using open-weight models and free Google Colab GPU compute (NVIDIA T4).
- No paid AI model APIs were used for model training or inference.
- Libraries used include PyTorch, Transformers, PEFT, and Accelerate.
- Reinforcement learning was documented as a proposed pipeline but was not executed.
