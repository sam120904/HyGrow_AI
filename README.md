<p align="center">
  <img src="docs/media/hygrow-ai-banner.jpg" width="100%" alt="Illustration of three leaves on a glass tray, including one with brown spots">
</p>

<h1 align="center">HyGrow AI</h1>

<p align="center"><strong>Classify bell pepper, potato, and tomato leaves from a photo.</strong></p>

<p align="center">
  <a href="https://docs.pytorch.org/vision/stable/models/mobilenetv3.html"><img src="https://img.shields.io/badge/Model-MobileNetV3%20Large-0E4F3B" alt="MobileNetV3 Large model"></a>
  <a href="https://onnxruntime.ai/docs/"><img src="https://img.shields.io/badge/Runtime-ONNX%20Runtime-292929" alt="ONNX Runtime"></a>
  <a href="https://huggingface.co/datasets/mohanty/PlantVillage/tree/9e97599868962bd0079b8db4b7f1efa9185fa1e7"><img src="https://img.shields.io/badge/Dataset-PlantVillage-0E4F3B" alt="Pinned PlantVillage dataset"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/sam120904/hydro-disease-detector">Hugging Face Space</a> ·
  <a href="#quick-start">Run locally</a> ·
  <a href="#train-and-evaluate">Train and evaluate</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="https://github.com/Vaibhavsh0120/HyGrow">HyGrow project</a>
</p>

HyGrow AI provides one leaf-image classifier with 15 supported labels. Bell pepper has two labels, potato has three, and tomato has ten. Each crop has a healthy class. [Exact model labels](hydro-disease/class_names.json)

| Feature | What it does |
| --- | --- |
| **Predict** | Accepts one leaf photo, runs the bundled ONNX model on CPU, and displays up to five labels with scores in Gradio. |
| **Train** | Prepares PlantVillage splits by physical leaf and fine-tunes a MobileNetV3 Large classifier. |
| **Evaluate** | Reports accuracy, macro F1, per-class precision, recall, F1, and support on a chosen split. |
| **Export** | Converts a PyTorch checkpoint to ONNX for local use or a Gradio Space. |

## Documentation

| Topic | Start here |
| --- | --- |
| Model and data flow | [How it works](#how-it-works) |
| Run the bundled model | [Quick start](#quick-start) |
| Reproduce training, evaluation, and ONNX export | [Train and evaluate](#train-and-evaluate) · [Confusion matrix](#confusion-matrix) |
| Supported labels and limits | [Dataset and model scope](#dataset-and-model-scope) · [Exact labels](hydro-disease/class_names.json) |
| Serve the model and connect HyGrow | [Deploy inference](#deploy-inference) · [Backend model settings](https://github.com/Keys-3/HyGrow_Software/tree/main/Backend#plant-models) |
| Find source files and historical artifacts | [Repository map](#repository-map) |

## How it works

```mermaid
flowchart LR
    subgraph Training["Training and evaluation"]
        direction TB
        Dataset["Pinned PlantVillage color data"] --> Prepare["Split by leaf ID"]
        Prepare -->|"Train and validation"| Fit["Fine-tune MobileNetV3 Large"]
        Fit --> Checkpoint["Best validation checkpoint"]
        Prepare -->|"Held-out test"| Evaluate["Evaluation report"]
        Checkpoint --> Evaluate
    end
    subgraph Inference["Image inference"]
        direction TB
        Photo["Leaf photo"] --> Preprocess["Resize and normalize"]
        Preprocess --> Runtime["ONNX Runtime on CPU"]
        Runtime --> Gradio["Gradio scores and /predict"]
    end
    Training --> Export["Export checkpoint to ONNX"] --> Inference
```

## Quick start

Run the bundled model on Windows with Git and Python 3.12. If you already have the HyGrow workspace, start inside `HyGrow_AI/hydro-disease` and skip the clone.

```powershell
git clone https://github.com/sam120904/HyGrow_AI.git
Set-Location HyGrow_AI/hydro-disease
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open the local URL printed in the terminal and upload a photo. The app loads its model and labels from the script directory. Keep `disease_detector.onnx.data` beside `disease_detector.onnx`. Set `HYGROW_MODEL_PATH` to the absolute path of another compatible export to try it locally.

On macOS or Linux, create the environment with `python3.12 -m venv .venv`, then use `.venv/bin/python` for the remaining Python commands.

## Train and evaluate

From `hydro-disease`, use the virtual environment above. The first run downloads PlantVillage and pretrained weights. Allow several GB of disk space. A compatible CUDA setup can speed up training.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe -X utf8 train.py --checkpoint data/retrained/mobilenetv3_best.pth
.\.venv\Scripts\python.exe -X utf8 evaluate.py --split test --checkpoint data/retrained/mobilenetv3_best.pth
.\.venv\Scripts\python.exe -X utf8 export.py --checkpoint data/retrained/mobilenetv3_best.pth --output data/retrained/disease_detector.onnx
```

| Output | Where to find it |
| --- | --- |
| Prepared data and manifest | `data/plantvillage-hf/` contains the splits and `manifest.json` with the source revision, seed, validation fraction, class order, and image counts. |
| New training checkpoint | `data/retrained/mobilenetv3_best.pth` stores the weights with the highest validation accuracy. |
| Test metrics | `models/checkpoints/eval_test.json` records overall and per-class metrics. Scores are percentages and support is an image count. |
| Inference export | `data/retrained/disease_detector.onnx` and any `.onnx.data` sidecar it creates. |

The examples put the new weights and export under the Git-ignored `data/` directory. `prepare_data.py` requires an empty destination. Reuse a prepared dataset for subsequent runs, or pass `--output PATH` and use the same path with `train.py --data-dir PATH` and `evaluate.py --dataset-root PATH`. For a custom folder, use `evaluate.py --split custom --data-dir PATH`. Package versions and GPU kernels can affect training results even with a fixed seed. The training dependency list includes the ONNX exporter dependencies. [PyTorch ONNX exporter](https://docs.pytorch.org/docs/stable/onnx.html)

<details>
<summary>Run training in Colab</summary>

Clone the standalone AI repository into `/content/HyGrow_AI` or adjust the path to your checkout. Use a GPU runtime when available.

```python
%cd /content/HyGrow_AI/hydro-disease
%pip install -r requirements-train.txt
!python prepare_data.py && python train.py --checkpoint data/retrained/mobilenetv3_best.pth && python evaluate.py --split test --checkpoint data/retrained/mobilenetv3_best.pth && python export.py --checkpoint data/retrained/mobilenetv3_best.pth --output data/retrained/disease_detector.onnx
```

</details>

### Confusion matrix

After retraining, plot the held-out test predictions with the new checkpoint.

```powershell
.\.venv\Scripts\python.exe -X utf8 confusion_matrix.py --checkpoint data/retrained/mobilenetv3_best.pth
```

The plot uses `data/plantvillage-hf/test` and saves to `data/reports/confusion_matrix.png` by default. Use `--data-dir` to select another prepared test folder and `--output` to choose where to save the figure. The tracked historical figure stays in `models/`.

## Dataset and model scope

Data preparation selects the 15 HyGrow classes from the `color` configuration of `mohanty/PlantVillage` at revision `9e97599868962bd0079b8db4b7f1efa9185fa1e7`. The dataset card lists CC BY-SA 3.0. [Authors’ dataset repository](https://github.com/spMohanty/PlantVillage-Dataset) · [Pinned Hugging Face dataset](https://huggingface.co/datasets/mohanty/PlantVillage/tree/9e97599868962bd0079b8db4b7f1efa9185fa1e7)

The preparation script keeps the source test partition. It assigns 15% of the leaf ID hash range from the source training partition to validation by default, then checks that each physical leaf stays in one partition. It writes the selected source classes in the model’s label order.

Cite Mohanty, Hughes, and Salathé, *Using Deep Learning for Image-Based Plant Disease Detection*, Frontiers in Plant Science (2016), when using the dataset or reporting results. [DOI 10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419)

The bundled weights, ONNX model, and historical confusion matrix predate this leaf-grouped pipeline. Retrain and evaluate before reporting results from the current split. PlantVillage images were collected under controlled conditions. Accuracy on greenhouse, field, or onboard camera photos needs separate validation. Treat the model’s scores as suggestions for one of its supported labels.

## Deploy inference

Create a Gradio Space with `sdk: gradio` and `app_file: app.py` in its README metadata. Copy `app.py`, `class_names.json`, `requirements.txt`, `disease_detector.onnx`, and its `.onnx.data` sidecar when present into the Space root. To serve a newly trained model, upload the new export and its matching sidecar. [Hugging Face Space configuration](https://huggingface.co/docs/hub/spaces-config-reference)

The named Gradio API endpoint is `/predict`. It accepts one image in the `image` input. Set `HYGROW_DISEASE_DETECTION_SPACE` in the HyGrow backend to select a Space in `owner/name` format.

## Repository map

| Path | Purpose |
| --- | --- |
| [`app.py`](hydro-disease/app.py) and [`class_names.json`](hydro-disease/class_names.json) | Inference and ordered output labels |
| [`prepare_data.py`](hydro-disease/prepare_data.py) and [`dataset.py`](hydro-disease/dataset.py) | Data preparation and image transforms |
| [`train.py`](hydro-disease/train.py) and [`evaluate.py`](hydro-disease/evaluate.py) | Transfer learning and split metrics |
| [`export.py`](hydro-disease/export.py) | Checkpoint export to ONNX |
| [`confusion_matrix.py`](hydro-disease/confusion_matrix.py) | Optional figure from a selected checkpoint and test folder |
| [`requirements.txt`](hydro-disease/requirements.txt) and [`requirements-train.txt`](hydro-disease/requirements-train.txt) | Serving and training dependencies |
| [`disease_detector.onnx`](hydro-disease/disease_detector.onnx) and [external model data](hydro-disease/disease_detector.onnx.data) | Bundled model files used for inference |
| [Bundled checkpoint](hydro-disease/models/checkpoints/mobilenetv3_best.pth) and [historical confusion matrix](hydro-disease/models/confusion_matrix.png) | Artifacts from before the leaf-grouped training pipeline |
