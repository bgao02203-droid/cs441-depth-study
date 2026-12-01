import argparse
import csv
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import ImageDraw

from project import comparison_rows, grouped_intervals, open_image, write_csv


MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
QUESTION = "Which boxed object is physically closer to the camera, A or B? Reply with only A or B."


def mark_pair(image, row):
    draw = ImageDraw.Draw(image)
    font_size = max(16, round(image.width / 29))
    for label, color in (("A", "#006aab"), ("B", "#ad2d14")):
        x1, y1, x2, y2 = json.loads(row[f"{label.lower()}_box"])
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=max(2, font_size // 7))
        # Anchor labels to different corners so partially overlapping boxes remain identifiable.
        x = x1 if label == "A" else max(0, x2 - font_size)
        y = y1 if label == "A" else max(0, y2 - font_size)
        draw.rectangle((x, y, x + font_size, y + font_size), fill=color)
        draw.text((x + font_size / 2, y + font_size / 2), label,
                  fill="white", font_size=font_size, anchor="mm")
    return image


def answer_letter(text):
    match = re.fullmatch(r"\s*([AB])\s*\.?\s*", text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else "invalid"


def run(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    with args.predictions.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No holdout predictions")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    if args.image_longest_edge is not None:
        if args.image_longest_edge < 512:
            raise ValueError("--image-longest-edge must be at least 512 pixels")
        processor.image_processor.size = {"longest_edge": args.image_longest_edge}
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, use_safetensors=True
    ).to(device).eval()

    def generate(path, prompt):
        messages = [{"role": "user", "content": [
            {"type": "image", "path": str(path)}, {"type": "text", "text": prompt},
        ]}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=8)
        return processor.batch_decode(
            generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )[0].strip()

    output = []
    with TemporaryDirectory() as temp:
        image_path = Path(temp) / "pair.png"
        for index, row in enumerate(rows, 1):
            image = open_image(args.manifest.parent / row["image"])
            mark_pair(image, row).save(image_path)
            plain = generate(image_path, QUESTION)
            aided = generate(
                image_path, f"An estimated depth cue is: {row['spatial_token']}.\n{QUESTION}"
            )
            output.append({
                "pair_id": row["pair_id"], "scene": row["scene"], "answer": row["ground_truth"],
                "model_cue": row["spatial_token"], "image_only_raw": plain,
                "image_plus_token_raw": aided, "image_only": answer_letter(plain),
                "image_plus_token": answer_letter(aided),
            })
            print(f"{index}/{len(rows)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "qa_predictions.csv", output)
    names = ("image_only", "image_plus_token")
    correctness = np.array([[row[name] == row["answer"] for row in output] for name in names])
    totals, intervals = grouped_intervals(correctness, [row["scene"] for row in output])
    write_csv(args.out / "qa_metrics.csv", [{
        "condition": name, "accuracy": float(correctness[index].mean()),
        "accuracy_ci_low": float(intervals[index, 0]),
        "accuracy_ci_high": float(intervals[index, 1]),
        "invalid_answers": sum(row[name] == "invalid" for row in output), "pairs": len(output),
    } for index, name in enumerate(names)])
    write_csv(args.out / "qa_comparison.csv", comparison_rows(names, totals, correctness))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare visual QA with and without a predicted depth cue.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision")
    parser.add_argument("--image-longest-edge", type=int)
    run(parser.parse_args())
