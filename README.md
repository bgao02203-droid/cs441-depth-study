# Depth-Aware Spatial Relation Modeling

This CS 441 prototype takes an RGB photo and two marked object boxes and predicts which object is closer to the camera. It returns a relation such as `A NEARER_THAN B`. The optional spatial QA experiment measures whether providing that relation changes a vision-language model's accuracy.

The study release includes 48 public photographs and 57 labeled pairs. The team completed a manual review and confirmed the study labels and test examples.

- [Dataset provenance and split protocol](data/README.txt)
- [Annotation manifest](data/manifest.jsonl)
- [Image credits and licenses](data/sources.csv)
- [Experiment results and reproduction details](results/experiment-notes.txt)

## Install and verify

Use Python 3.10 or newer. On Windows, run these commands in PowerShell from the extracted project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe smoke_test.py
.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt
```

Use `.venv/bin/python` on macOS or Linux. The smoke test makes temporary synthetic files and checks the evaluation and single-photo prediction paths. Keep its results out of the course report. Model weights download on first use. If model inference is slow locally, copy the project and its labeled data folder to a GPU environment such as Colab, then run the same commands using that environment's Python. Annotate photos locally.

## Collect and label public photos

1. Select individual Wikimedia Commons photographs with credible depth cues. Record each original file page, author, license, and any crop or resize.
2. Use the same scene ID for repeated angles of the same setup and assign each scene to one split before running the models. A starting target is roughly 60% train, 20% validation, and 20% test by scene. Avoid near-duplicates and develop the selection and annotation rules on the train and validation scenes. Hold out the test scenes from tuning.
3. Put originals under `originals`. The optional preparation command makes upright copies limited to 1280 pixels on the long edge. Freeze those copies before annotating. Store the copies and manifest under the same `data` directory to keep paths portable.
4. In the annotation tool, enter a scene ID and split, draw a tight box around each clearly identifiable object, and click **Save photo**. Supply the original photo page URL and choose which object is nearer for each pair, or choose **Cannot determine**. For decided pairs, record the evidence, such as clear physical occlusion, visible placement on a common surface with an unambiguous front–back separation, or a different view of the same setup. Apparent object size alone is insufficient. If more than one person annotates, write separate manifests in the same `data` directory and merge reviewed records.
5. Have a second reader independently review a sample of test labels before model inference, and resolve or exclude disagreements. Record how many photos and pairs survived screening. The pipeline reports uncertain and unlabeled pairs separately and excludes both from model scoring. Camera-relative order is an ordinal label. It has no measured distance or centimeter threshold.

```powershell
.\.venv\Scripts\python.exe prepare_photos.py originals data/photos
.\.venv\Scripts\python.exe annotate.py data/manifest.jsonl
.\.venv\Scripts\python.exe project.py validate data/manifest.jsonl
```

The annotation tool needs Tkinter, included with standard Python.org Windows installers. You can also enter a manifest manually, one JSON object per line. Use each photo's upright pixel coordinates, with left/top inclusive and right/bottom exclusive. The following illustrates the file shape.

```json
{"image":"photos/scene01.jpg","source_url":"https://example.org/original-photo","scene":"layout-01","split":"train","objects":[{"id":"mug","box":[120,193,296,452]},{"id":"box","box":[260,85,620,307]}],"pairs":[{"a":"mug","b":"box","nearer":"mug","evidence":"The mug visibly occludes the box."}]}
```

Use `"nearer": null` when the order cannot be determined. Put each unordered object pair in the manifest at most once. The validation command checks image bounds, duplicate photos and source URLs, scene grouping, and inconsistent pair labels before any model is downloaded. The optional `annotate.py --measured` workflow retains support for photos that already have real centimeter measurements.

## Run the experiment

```powershell
.\.venv\Scripts\python.exe project.py depth data/manifest.jsonl --cache depth-cache --revision 5426e4f0f36572d16453bbda7a8389317b1bef99
.\.venv\Scripts\python.exe project.py evaluate data/manifest.jsonl --cache depth-cache --out results
.\.venv\Scripts\python.exe spatial_qa.py data/manifest.jsonl results/predictions.csv --out results/qa --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad --image-longest-edge 768
```

The first command runs Depth Anything V2 Small. Its relative predictions have the inverse-depth direction, so larger values correspond to nearer points. The cache stores the raw arrays. The second command compares box-median inverse depth, L2-regularized logistic regression, and a one-hidden-layer MLP. Both learned models use the same differences in box geometry and depth statistics. The validation split selects hyperparameters and the model that supplies the QA cue. Pairs from the test split appear once with their A/B orientation determined by a hash of the image and object IDs.

Inspect `summary.json` for split counts, selected settings, and excluded pairs. Use `metrics.csv` for accuracy and macro-F1 and `accuracy.png` for the accuracy plot. Accuracy intervals resample whole scenes. `comparisons.csv` reports two-sided scene-level paired label-swap tests with Holm adjustment across the three comparisons. Interpret intervals and p-values in light of the number of held-out scenes. `predictions.csv` includes model outputs, label evidence, and source URLs for inspecting errors.

The third command is the downstream experiment. It gives SmolVLM2 the same A/B-marked photo and question in both conditions and adds the predicted relation in one condition. Strictly parsed answers outside A or B count as wrong. This experiment measures the effect of a direct predicted hint on binary depth questions.

## Predict one new photo

Supply two boxes in upright pixel coordinates. Pass the saved model artifact to use the candidate selected on validation. If you omit that argument, the command uses the median-depth baseline.

```powershell
.\.venv\Scripts\python.exe project.py predict data/photos/new.jpg --box-a 120 193 296 452 --box-b 425 85 620 307 --models results/models.json
```

The median model reports an inverse-depth margin. The learned models report an uncalibrated score for A being closer. Exact ties are resolved as A in all three classifiers. This prototype assumes externally provided object boxes.

## Photo attribution

The photo authors, source pages, and individual licenses are listed in [the source catalog](data/sources.csv). Attribution and license terms also apply to the photos used in the review sheets.

## Model references

- [Depth Anything V2 official implementation](https://github.com/DepthAnything/Depth-Anything-V2)
- [Depth Anything V2 Transformers implementation and inference](https://huggingface.co/docs/transformers/model_doc/depth_anything_v2)
- [SmolVLM2 model card](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
