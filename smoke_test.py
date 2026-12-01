from pathlib import Path
from itertools import combinations
import csv
import hashlib
import json
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from project import macro_f1, paired_p_value, read_manifest, validate_ordinal
from spatial_qa import answer_letter, mark_pair


def run(directory):
    manifest = directory / "synthetic.jsonl"
    cache = directory / "cache"
    out = directory / "out"
    cache.mkdir()
    records = []
    for split_index, split in enumerate(("train", "validation", "test")):
        for scene in range(6):
            image_path = directory / f"{split}-{scene}.png"
            background = (35 + split_index * 15, 45 + scene * 10, 90)
            Image.new("RGB", (96, 72), background).save(image_path)
            depths = np.full((72, 96), 0.1, dtype=np.float32)
            objects = []
            for index, cm in enumerate((45, 70, 74, 115)):
                box = [index * 22 + 2, 12, index * 22 + 18, 44]
                x1, y1, x2, y2 = box
                depths[y1:y2, x1:x2] = 45 / cm
                objects.append({"id": f"item-{index}", "box": box, "distance_cm": cm})
            if scene == 0:
                depths[12:44, 2:18] = 0.2
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            np.save(cache / f"{digest}.npy", depths, allow_pickle=False)
            records.append({"image": image_path.name, "split": split,
                            "scene": f"{split}-{scene}", "objects": objects})
    manifest.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    subprocess.run([
        sys.executable, str(Path(__file__).with_name("project.py")), "evaluate", str(manifest),
        "--cache", str(cache), "--out", str(out),
    ], check=True, capture_output=True, text=True)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["splits"]["test"]["eligible_pairs"] == 30
    assert summary["splits"]["test"]["excluded_near_ties"] == 6
    with (out / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        metrics = {row["model"]: float(row["accuracy"]) for row in csv.DictReader(stream)}
    assert abs(metrics["median_depth"] - 0.9) < 1e-8
    assert set(metrics) == {"median_depth", "logistic", "mlp"}
    assert paired_p_value(np.array([2, 2])) == 0.5
    assert macro_f1(np.array([0, 1]), np.array([0, 1])) == 1
    with (out / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        predictions = list(csv.DictReader(stream))
    assert len({row["pair_id"] for row in predictions}) == 30
    assert all(row["spatial_token"].startswith(row[row["selected_model"]]) for row in predictions)
    row = predictions[0]
    photo = directory / row["image"]
    digest = hashlib.sha256(photo.read_bytes()).hexdigest()
    process = subprocess.run([
        sys.executable, str(Path(__file__).with_name("project.py")), "predict", str(photo),
        "--box-a", *map(str, json.loads(row["a_box"])), "--box-b", *map(str, json.loads(row["b_box"])),
        "--depth-map", str(cache / f"{digest}.npy"), "--models", str(out / "models.json"),
    ], check=True, capture_output=True, text=True)
    assert json.loads(process.stdout)["spatial_token"] == row["spatial_token"]
    assert answer_letter(" B. ") == "B" and answer_letter("A or B") == "invalid"
    with Image.open(directory / predictions[0]["image"]) as image:
        assert mark_pair(image, predictions[0]).getpixel(tuple(json.loads(predictions[0]["a_box"])[:2])) != (65, 45, 90)
    with Image.open(out / "accuracy.png") as plot:
        plot.verify()

    ordinal = directory / "ordinal.jsonl"
    ordinal_output = directory / "ordinal-results"
    for index, record in enumerate(records):
        record["source_url"] = f"https://example.org/synthetic/{index}"
        record["pairs"] = []
        for first, second in combinations(record["objects"], 2):
            if index % 6 == 0 and (first["id"], second["id"]) == ("item-0", "item-3"):
                continue
            nearer = first["id"] if second["distance_cm"] - first["distance_cm"] >= 10 else None
            record["pairs"].append({
                "a": first["id"], "b": second["id"], "nearer": nearer,
                "evidence": "Known synthetic order" if nearer else "Synthetic near tie",
            })
        for obj in record["objects"]:
            del obj["distance_cm"]
    ordinal.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    command = [sys.executable, str(Path(__file__).with_name("project.py"))]
    proc = subprocess.run([*command, "validate", str(ordinal)], check=True, capture_output=True, text=True)
    counts = json.loads(proc.stdout)["test"]
    assert counts["ordinal_pairs"] == counts["eligible_pairs"] == 29
    assert counts["excluded_uncertain"] == 6 and counts["excluded_unlabeled"] == 1
    assert counts["excluded_near_ties"] == 0
    subprocess.run(
        [*command, "evaluate", str(ordinal), "--cache", str(cache), "--out", str(ordinal_output)],
        check=True, capture_output=True, text=True,
    )
    previous_labels = {row["pair_id"]: row["ground_truth"] for row in predictions}
    with (ordinal_output / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        ordinal_rows = list(csv.DictReader(stream))
    assert len(ordinal_rows) == 29
    for row in ordinal_rows:
        assert row["ground_truth"] == previous_labels[row["pair_id"]]
        assert row["gap_cm"] == "" and row["label_evidence"] == "Known synthetic order"
        assert row["source_url"].startswith("https://example.org/synthetic/")
    sample = {
        "source_url": "https://example.org/cycle",
        "pairs": [{"a": a, "b": b, "nearer": a, "evidence": "fixture"}
                  for a, b in (("a", "b"), ("b", "c"), ("c", "a"))],
    }
    try:
        validate_ordinal(sample, {"a", "b", "c"})
    except ValueError as error:
        assert "circular" in str(error)
    else:
        raise AssertionError("Contradictory pair labels did not raise an error")

    records[-1]["scene"] = records[0]["scene"]
    manifest.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    try:
        read_manifest(manifest)
    except ValueError as error:
        assert "same scene" in str(error)
    else:
        raise AssertionError("Cross-split scene leakage did not raise an error")
    print("Synthetic smoke test passed. These data are only a software fixture.")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
