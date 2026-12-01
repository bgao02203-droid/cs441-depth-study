import argparse
import csv
from graphlib import CycleError, TopologicalSorter
import hashlib
import itertools
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageDraw, ImageOps


SPLITS = {"train", "validation", "test"}
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
MODELS = ("median_depth", "logistic", "mlp")
SEED = 441


def open_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_ordinal(record, ids):
    source_url = record["source_url"]
    if not isinstance(source_url, str):
        raise ValueError("source_url must be a photo page URL")
    source = urlsplit(source_url)
    if source.scheme not in {"https", "http"} or not source.hostname:
        raise ValueError("ordinal photos require a source_url for the original photo page")
    if not isinstance(record["pairs"], list) or not record["pairs"]:
        raise ValueError("provide at least one explicitly annotated pair")
    annotations = {}
    order = TopologicalSorter()
    for pair in record["pairs"]:
        a, b, nearer = pair["a"], pair["b"], pair["nearer"]
        if not isinstance(a, str) or not isinstance(b, str) or a not in ids or b not in ids or a == b:
            raise ValueError("each pair must refer to two different annotated objects")
        key = tuple(sorted((a, b)))
        if key in annotations:
            raise ValueError(f"duplicate annotation for pair {key}")
        if nearer is not None and nearer not in (a, b):
            raise ValueError("nearer must be either pair object's ID or null")
        evidence = pair.get("evidence", "")
        if not isinstance(evidence, str) or (nearer is not None and not evidence.strip()):
            raise ValueError("each decided pair needs a short evidence note")
        annotations[key] = (nearer, evidence.strip())
        if nearer is not None:
            order.add(b if nearer == a else a, nearer)
    try:
        order.prepare()
    except CycleError as error:
        raise ValueError("ordinal labels contain a circular closer-than order") from error
    return annotations


def read_manifest(path):
    records = []
    scene_splits = {}
    image_hashes = set()
    source_pages = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                split = record["split"]
                scene = record["scene"]
                if split not in SPLITS or not isinstance(scene, str) or not scene.strip():
                    raise ValueError("provide a scene ID and a valid split")
                if scene_splits.setdefault(scene, split) != split:
                    raise ValueError("the same scene occurs in multiple splits")
                image_path = (path.parent / record["image"]).resolve()
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                if digest in image_hashes:
                    raise ValueError("duplicate photo")
                image_hashes.add(digest)
                objects = record["objects"]
                ordinal = "pairs" in record
                width, height = open_image(image_path).size
                ids = set()
                for obj in objects:
                    object_id = obj["id"]
                    if not isinstance(object_id, str) or not object_id.strip() or object_id in ids:
                        raise ValueError("object IDs must be nonempty and unique within a photo")
                    ids.add(object_id)
                    x1, y1, x2, y2 = obj["box"]
                    if not all(type(value) is int for value in obj["box"]) or not (
                        0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
                    ):
                        raise ValueError(f"invalid pixel box for {object_id}")
                    if ordinal:
                        if "distance_cm" in obj:
                            raise ValueError("use ordinal labels or measured distances for each photo")
                    else:
                        distance = float(obj["distance_cm"])
                        if not math.isfinite(distance) or distance <= 0:
                            raise ValueError("each object requires a positive measured distance")
                if len(objects) < 2:
                    raise ValueError("each photograph requires at least two annotated objects")
                if ordinal:
                    record["_ordinal"] = validate_ordinal(record, ids)
                    source = urlsplit(record["source_url"])
                    source_key = source.hostname, source.path.rstrip("/"), source.query
                    if source_key in source_pages:
                        raise ValueError("duplicate photo source page")
                    source_pages.add(source_key)
                record["_path"] = image_path
                record["_hash"] = digest
                records.append(record)
            except (OSError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}, line {line_number}: {error}") from error
    if not records:
        raise ValueError("manifest contains no photographs")
    return records


def cache_path(cache, record):
    return cache / f'{record["_hash"]}.npy'


def depth_estimator(model_name=DEPTH_MODEL, revision=None):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(model_name, revision=revision, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(
        model_name, revision=revision, use_safetensors=True
    ).to(device).eval()

    def estimate(image):
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        depth = processor.post_process_depth_estimation(
            outputs, target_sizes=[(image.height, image.width)]
        )[0]["predicted_depth"]
        return depth.detach().cpu().float().numpy()

    return estimate


def infer_depth(args):
    records = read_manifest(args.manifest)
    args.cache.mkdir(parents=True, exist_ok=True)
    if all(cache_path(args.cache, record).is_file() for record in records):
        print("All depth maps are already cached.")
        return
    estimate = depth_estimator(args.model, args.revision)
    for index, record in enumerate(records, 1):
        destination = cache_path(args.cache, record)
        if destination.is_file():
            continue
        depth = estimate(open_image(record["_path"]))
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, depth, allow_pickle=False)
        temporary.replace(destination)
        print(f"{index}/{len(records)} {record['image']}", flush=True)


def object_features(depth, obj):
    height, width = depth.shape
    x1, y1, x2, y2 = obj["box"]
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid image box: {obj['id']} {obj['box']}")
    crop = depth[y1:y2, x1:x2]
    pad_x, pad_y = (x2 - x1) // 5, (y2 - y1) // 5
    center = depth[y1 + pad_y:y2 - pad_y, x1 + pad_x:x2 - pad_x]
    low, median, high = np.percentile(crop, [10, 50, 90])
    return np.array([
        median, np.median(center), low, high, high - low,
        (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
        (x2 - x1) / width, (y2 - y1) / height, y2 / height,
    ])


def normalize_depth(depth, image):
    if depth.shape != (image.height, image.width) or not np.isfinite(depth).all():
        raise ValueError("Depth map must be finite and match the photo's pixel dimensions")
    lower, upper = np.percentile(depth, [5, 95])
    return (depth - lower) / max(upper - lower, 1e-8)


def reference_pairs(records, minimum_gap):
    pairs = []
    excluded = {split: dict.fromkeys(("near_tie", "uncertain", "unlabeled"), 0)
                for split in SPLITS}
    for record in records:
        objects = {obj["id"]: obj for obj in record["objects"]}
        ordinal = record.get("_ordinal")
        for first, second in itertools.combinations(sorted(objects), 2):
            identity = json.dumps([record["_hash"], first, second])
            a, b = objects[first], objects[second]
            gap = None
            evidence = ""
            if ordinal is None:
                gap = abs(float(a["distance_cm"]) - float(b["distance_cm"]))
                if gap < minimum_gap:
                    excluded[record["split"]]["near_tie"] += 1
                    continue
                nearer = min((a, b), key=lambda obj: float(obj["distance_cm"]))["id"]
            elif (first, second) not in ordinal:
                excluded[record["split"]]["unlabeled"] += 1
                continue
            else:
                nearer, evidence = ordinal[first, second]
                if nearer is None:
                    excluded[record["split"]]["uncertain"] += 1
                    continue
            if hashlib.sha256(identity.encode()).digest()[0] % 2:
                a, b = b, a
            pairs.append({
                "pair_id": hashlib.sha256(identity.encode()).hexdigest()[:20],
                "image": record["image"], "scene": record["scene"], "split": record["split"],
                "a": a["id"], "b": b["id"], "a_box": a["box"], "b_box": b["box"],
                "label_type": "measured" if ordinal is None else "ordinal",
                "source_url": record.get("source_url", ""), "label_evidence": evidence,
                "gap_cm": gap, "y": int(a["id"] == nearer), "_record": record,
            })
    return pairs, excluded


def add_features(pairs, cache):
    current = None
    for pair in pairs:
        record = pair["_record"]
        if record is not current:
            file = cache_path(cache, record)
            if not file.is_file():
                raise ValueError(f"Missing depth map for {record['image']}. Run the depth command first.")
            depth = normalize_depth(np.load(file, allow_pickle=False), open_image(record["_path"]))
            features = {obj["id"]: object_features(depth, obj) for obj in record["objects"]}
            current = record
        pair["x"] = features[pair["a"]] - features[pair["b"]]


def summarize_pairs(records, pairs, excluded):
    splits = {}
    for split in sorted(SPLITS):
        selected = [pair for pair in pairs if pair["split"] == split]
        splits[split] = {
            "photos": sum(record["split"] == split for record in records),
            "scenes_with_eligible_pairs": len({pair["scene"] for pair in selected}),
            "eligible_pairs": len(selected),
            "ordinal_pairs": sum(pair["label_type"] == "ordinal" for pair in selected),
            "labels_a": sum(pair["y"] for pair in selected),
            "labels_b": sum(1 - pair["y"] for pair in selected),
            "excluded_near_ties": excluded[split]["near_tie"],
            "excluded_uncertain": excluded[split]["uncertain"],
            "excluded_unlabeled": excluded[split]["unlabeled"],
        }
    return splits


def load_reference(args):
    if not math.isfinite(args.minimum_gap_cm) or args.minimum_gap_cm <= 0:
        raise ValueError("--minimum-gap-cm must be finite and positive")
    records = read_manifest(args.manifest)
    pairs, excluded = reference_pairs(records, args.minimum_gap_cm)
    return pairs, summarize_pairs(records, pairs, excluded)


def validate(args):
    _, summary = load_reference(args)
    print(json.dumps(summary, indent=2))


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -40, 40)))


def predict_probability(model, values):
    values = values / np.asarray(model["scale"])
    if model["input_weights"] is not None:
        values = np.tanh(values @ np.asarray(model["input_weights"]))
    return sigmoid(values @ np.asarray(model["output_weights"]))


def fit_model(x, y, hidden, regularization):
    # Reversing each training pair supplies identical evidence in both directions.
    x = np.concatenate([x, -x])
    y = np.concatenate([y, 1 - y])
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1
    x = x / scale
    rng = np.random.default_rng(SEED)
    if hidden:
        input_weights = rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], hidden))
        output_weights = rng.normal(0, 1 / np.sqrt(hidden), hidden)
    else:
        output_weights = np.zeros(x.shape[1])
    for _ in range(600):
        if hidden:
            activations = np.tanh(x @ input_weights)
        else:
            activations = x
        error = (sigmoid(activations @ output_weights) - y) / len(y)
        if hidden:
            gradient = x.T @ (np.outer(error, output_weights) * (1 - activations ** 2))
            input_weights -= 0.08 * (gradient + regularization * input_weights)
        output_weights -= 0.08 * (activations.T @ error + regularization * output_weights)

    return {"scale": scale.tolist(), "input_weights": input_weights.tolist() if hidden else None,
            "output_weights": output_weights.tolist()}


def choose_model(x_train, y_train, x_val, y_val, candidates):
    best_key = None
    for hidden, regularization in candidates:
        model = fit_model(x_train, y_train, hidden, regularization)
        probability = np.clip(predict_probability(model, x_val), 1e-8, 1 - 1e-8)
        log_loss = -np.mean(y_val * np.log(probability) + (1 - y_val) * np.log(1 - probability))
        key = (-np.mean((probability >= 0.5) == y_val), log_loss)
        if best_key is None or key < best_key:
            best_key = key
            best_model = model
            best_settings = {"hidden_units": hidden, "l2": regularization,
                             "validation_accuracy": float(-key[0])}
    return best_model, best_settings


def grouped_intervals(correctness, groups):
    scene_ids, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    totals = np.array([np.bincount(inverse, weights=correct) for correct in correctness])
    rng = np.random.default_rng(SEED)
    samples = rng.integers(len(scene_ids), size=(4000, len(scene_ids)))
    boot = totals[:, samples].sum(axis=2) / counts[samples].sum(axis=1)
    return totals, np.percentile(boot, [2.5, 97.5], axis=1).T


def paired_p_value(scene_differences):
    observed = abs(scene_differences.sum())
    count = len(scene_differences)
    if count <= 16:
        signs = np.array(list(itertools.product([-1, 1], repeat=count)))
        return float(np.mean(np.abs(signs @ scene_differences) >= observed))
    rng = np.random.default_rng(SEED)
    samples = rng.choice([-1, 1], size=(9999, count))
    return float((1 + np.sum(np.abs(samples @ scene_differences) >= observed)) / 10000)


def comparison_rows(names, totals, correctness):
    rows = []
    for a, b in itertools.combinations(range(len(names)), 2):
        rows.append({
            "first": names[a], "second": names[b],
            "accuracy_difference": round(float(correctness[a].mean() - correctness[b].mean()), 6),
            "p_value": paired_p_value(totals[a] - totals[b]),
        })
    adjusted = 0
    for rank, row in enumerate(sorted(rows, key=lambda value: value["p_value"])):
        adjusted = max(adjusted, min(1.0, (len(rows) - rank) * row["p_value"]))
        row["holm_p_value"] = round(adjusted, 6)
        row["significant_at_05"] = adjusted < 0.05
    return rows


def macro_f1(y, prediction):
    values = []
    for label in (0, 1):
        hits = np.sum((y == label) & (prediction == label))
        denominator = np.sum(y == label) + np.sum(prediction == label)
        values.append(2 * hits / denominator if denominator else 0)
    return float(np.mean(values))


def plot_metrics(path, rows):
    image = Image.new("RGB", (820, 308), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 16), "Holdout pairwise accuracy with 95% scene-bootstrap intervals",
              fill="#17243b", font_size=19)
    start, width = 170, 560
    for tick in range(6):
        x = start + width * tick / 5
        draw.line((x, 53, x, 234), fill="#e1e7ed")
        draw.text((x - 13, 243), f"{tick * 20}%", fill="#36495f", font_size=13)
    for index, row in enumerate(rows):
        y = 71 + 55 * index
        model = row["model"].replace("_", " ")
        draw.text((20, y + 4), model, fill="#17243b", font_size=16)
        draw.rectangle((start, y, start + width * row["accuracy"], y + 25), fill="#007e80")
        left = start + width * row["accuracy_ci_low"]
        right = start + width * row["accuracy_ci_high"]
        draw.line((left, y + 12, right, y + 12), fill="#17243b", width=3)
        for end in (left, right):
            draw.line((end, y + 6, end, y + 18), fill="#17243b", width=3)
        draw.text((745, y + 4), f'{row["accuracy"]:.1%}', fill="#17243b", font_size=16)
    draw.text((20, 275), f'{rows[0]["pairs"]} test pairs across {rows[0]["scenes"]} held-out scenes',
              fill="#36495f", font_size=14)
    image.save(path)


def evaluate(args):
    pairs, split_summary = load_reference(args)
    for split, counts in split_summary.items():
        if counts["scenes_with_eligible_pairs"] < 2 or not (
            counts["labels_a"] and counts["labels_b"]
        ):
            raise ValueError(f"{split} requires two or more scenes with pairs, and both A/B labels.")
    add_features(pairs, args.cache)
    datasets = {}
    for split in sorted(SPLITS):
        selected = [pair for pair in pairs if pair["split"] == split]
        y = np.array([pair["y"] for pair in selected])
        datasets[split] = (np.stack([pair["x"] for pair in selected]), y, selected)
    x_train, y_train, _ = datasets["train"]
    x_val, y_val, _ = datasets["validation"]
    x_test, y_test, test = datasets["test"]
    penalties = (0.001, 0.01, 0.1)
    logistic, logistic_settings = choose_model(
        x_train, y_train, x_val, y_val, [(0, alpha) for alpha in penalties]
    )
    mlp, mlp_settings = choose_model(
        x_train, y_train, x_val, y_val, list(itertools.product((8, 24), penalties))
    )
    settings = {"logistic": logistic_settings, "mlp": mlp_settings}
    val_accuracy = {
        "median_depth": float(np.mean((x_val[:, 0] >= 0) == y_val)),
        **{name: model_settings["validation_accuracy"] for name, model_settings in settings.items()},
    }
    chosen = max(MODELS, key=val_accuracy.get)
    probabilities = {"logistic": predict_probability(logistic, x_test),
                     "mlp": predict_probability(mlp, x_test)}
    predictions = np.array([
        x_test[:, 0] >= 0, probabilities["logistic"] >= 0.5, probabilities["mlp"] >= 0.5,
    ])
    accuracy = predictions == y_test
    totals, intervals = grouped_intervals(accuracy, [pair["scene"] for pair in test])
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = [{
        "model": name, "accuracy": float(accuracy[index].mean()),
        "macro_f1": macro_f1(y_test, predictions[index]),
        "accuracy_ci_low": float(intervals[index, 0]),
        "accuracy_ci_high": float(intervals[index, 1]),
        "pairs": len(test), "scenes": totals.shape[1],
    } for index, name in enumerate(MODELS)]
    write_csv(args.out / "metrics.csv", metrics)
    write_csv(args.out / "comparisons.csv", comparison_rows(MODELS, totals, accuracy))
    output = []
    for row_index, pair in enumerate(test):
        row = {key: value for key, value in pair.items() if key not in {"x", "_record"}}
        row["ground_truth"] = "A" if row.pop("y") else "B"
        for index, name in enumerate(MODELS):
            row[name] = "A" if predictions[index, row_index] else "B"
        row["selected_model"] = chosen
        winner = row[chosen]
        row["spatial_token"] = f"{winner} NEARER_THAN {'B' if winner == 'A' else 'A'}"
        row["median_depth_margin_a_minus_b"] = float(x_test[row_index, 0])
        for name, probability in probabilities.items():
            row[f"{name}_uncalibrated_p_a"] = float(probability[row_index])
        output.append(row)
    write_csv(args.out / "predictions.csv", output)
    plot_metrics(args.out / "accuracy.png", metrics)
    summary = {
        "minimum_gap_cm": args.minimum_gap_cm, "selected_by_validation": chosen,
        "validation_accuracy": val_accuracy, "learned_model_settings": settings,
        "splits": split_summary,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    artifact = {"selected": chosen, "logistic": logistic, "mlp": mlp}
    (args.out / "models.json").write_text(json.dumps(artifact), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def predict_photo(args):
    image = open_image(args.image)
    depth = (np.load(args.depth_map, allow_pickle=False) if args.depth_map
             else depth_estimator(args.model, args.revision)(image))
    depth = normalize_depth(depth, image)
    first = object_features(depth, {"id": "A", "box": args.box_a})
    second = object_features(depth, {"id": "B", "box": args.box_b})
    difference = first - second
    if args.models:
        models = json.loads(args.models.read_text(encoding="utf-8"))
        selected = models["selected"]
    else:
        selected = "median_depth"
    output = {"model": selected}
    if selected == "median_depth":
        output["inverse_depth_margin_a_minus_b"] = float(difference[0])
        a_is_nearer = difference[0] >= 0
    else:
        probability = float(predict_probability(models[selected], difference))
        output["uncalibrated_probability_a_is_nearer"] = probability
        a_is_nearer = probability >= 0.5
    output["spatial_token"] = "A NEARER_THAN B" if a_is_nearer else "B NEARER_THAN A"
    print(json.dumps(output, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Relative depth of two annotated objects.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (("depth", infer_depth), ("validate", validate), ("evaluate", evaluate)):
        command = commands.add_parser(name)
        command.add_argument("manifest", type=Path)
        if name != "validate":
            command.add_argument("--cache", type=Path, required=True)
        if name != "depth":
            command.add_argument("--minimum-gap-cm", type=float, default=10)
        if name == "evaluate":
            command.add_argument("--out", type=Path, required=True)
        if name == "depth":
            command.add_argument("--model", default=DEPTH_MODEL)
            command.add_argument("--revision")
        command.set_defaults(run=function)
    command = commands.add_parser("predict")
    command.add_argument("image", type=Path)
    command.add_argument("--box-a", type=int, nargs=4, required=True)
    command.add_argument("--box-b", type=int, nargs=4, required=True)
    command.add_argument("--models", type=Path)
    command.add_argument("--depth-map", type=Path)
    command.add_argument("--model", default=DEPTH_MODEL)
    command.add_argument("--revision")
    command.set_defaults(run=predict_photo)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
