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
  <a href="docs/TRAINING.md">Train and evaluate</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="https://github.com/Vaibhavsh0120/HyGrow">HyGrow project</a>
</p>

HyGrow AI powers the leaf-photo check in the HyGrow app. The bundled classifier recognizes **15 labels** across bell pepper, potato, and tomato, including healthy leaves for each crop. [Supported labels](hydro-disease/class_names.json)

## How it works

```mermaid
flowchart TD
    App["HyGrow app"] --> Backend["HyGrow backend"]
    Backend --> Predict["Gradio /predict"]
    Local["Local Gradio upload"] --> Predict
    Predict --> Model["Resize, normalize, and run ONNX on CPU"]
    Model --> Result["Ranked labels and scores"]
```

The training pipeline fine-tunes MobileNetV3 Large on PlantVillage and exports the checkpoint to ONNX. The bundled model predates the current leaf-grouped split. Treat scores as suggestions and validate performance separately on greenhouse or field photos. [Dataset and model scope](docs/TRAINING.md#dataset-and-model-scope)

## Quick start

With Git and Python 3.12 on Windows, use the commands below. In an existing workspace, start in `HyGrow_AI/hydro-disease` and skip cloning.

```powershell
git clone https://github.com/sam120904/HyGrow_AI.git
Set-Location HyGrow_AI/hydro-disease
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open the URL printed in the terminal and upload one leaf photo. [macOS and Linux setup](docs/INFERENCE.md#run-locally)

## Documentation

[Contributing](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Report a vulnerability](SECURITY.md) · [Reuse requires written permission](LICENSE)

| Guide | Covers |
| --- | --- |
| [Inference and deployment](docs/INFERENCE.md) | Local setup, custom exports, the Gradio endpoint, and the HyGrow backend connection |
| [Training and evaluation](docs/TRAINING.md) | Dataset preparation, Windows and Colab commands, metrics, confusion matrix, and ONNX export |
| [Backend model settings](https://github.com/Keys-3/HyGrow_Software/tree/main/Backend#plant-models) | Configure the Space used by the app |

---

### 🌱 Growing or building with HyGrow? [Give this repository a star ⭐](https://github.com/sam120904/HyGrow_AI) to help more growers and makers find it.
