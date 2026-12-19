
import argparse
import os
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_ADAPTER = "models/medicine_ocr_qwen25_lora_final"

def load_lexicon(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Lexicon file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def load_model(adapter_path):
    if not os.path.isdir(adapter_path):
        raise FileNotFoundError(
            f"LoRA adapter directory not found: {adapter_path}"
        )

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    processor = AutoProcessor.from_pretrained(adapter_path)

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        low_cpu_mem_usage=False
    )

    model = PeftModel.from_pretrained(
        base_model,
        adapter_path,
        is_trainable=False,
        low_cpu_mem_usage=False
    )
    model.eval()

    return model, processor

def predict_one(image_path, model, processor):
    image = Image.open(image_path).convert("RGB")

    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {
                "type": "text",
                "text": "Read the handwritten medicine name. Return only the exact text."
            }
        ]
    }]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        text=[prompt],
        images=[image],
        padding=True,
        return_tensors="pt"
    )

    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False
        )

    generated = output_ids[:, inputs["input_ids"].shape[1]:]

    prediction = processor.batch_decode(
        generated,
        skip_special_tokens=True
    )[0].strip()

    return prediction

def main():
    parser = argparse.ArgumentParser(
        description="Medicine Handwriting OCR Prediction"
    )
    parser.add_argument("--images", required=True)
    parser.add_argument("--lexicon", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    args = parser.parse_args()

    if not os.path.isdir(args.images):
        raise NotADirectoryError(args.images)

    # Load lexicon for compatibility with the assessment interface.
    # Do not force dictionary corrections: preserve exact transcription.
    lexicon = load_lexicon(args.lexicon)
    print(f"Lexicon entries loaded: {len(lexicon)}")

    model, processor = load_model(args.adapter)

    image_files = sorted([
        f for f in os.listdir(args.images)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))
    ])

    if not image_files:
        raise ValueError("No supported images found in input directory.")

    results = []

    for filename in tqdm(image_files, desc="Predicting"):
        image_path = os.path.join(args.images, filename)
        try:
            prediction = predict_one(image_path, model, processor)
        except Exception as exc:
            raise RuntimeError(
                f"Prediction failed for {filename}: {exc}"
            ) from exc

        results.append({
            "filename": filename,
            "prediction": prediction
        })

    output_df = pd.DataFrame(
        results,
        columns=["filename", "prediction"]
    )

    output_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(output_dir, exist_ok=True)
    output_df.to_csv(args.out, index=False)

    print(f"Predictions saved to: {args.out}")
    print(f"Total images processed: {len(output_df)}")

if __name__ == "__main__":
    main()
