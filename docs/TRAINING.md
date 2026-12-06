# Train and evaluate HyGrow AI

[AI overview](../README.md) · [Run or deploy inference](INFERENCE.md)

## Train and evaluate

From `hydro-disease`, use the [quick-start virtual environment](../README.md#quick-start). The first run downloads PlantVillage and pretrained weights. Allow several GB of disk space. A compatible CUDA setup can speed up training.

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

## Training and evaluation files

| Path | Purpose |
| --- | --- |
| [`prepare_data.py`](../hydro-disease/prepare_data.py) and [`dataset.py`](../hydro-disease/dataset.py) | Data preparation and image transforms |
| [`train.py`](../hydro-disease/train.py) and [`evaluate.py`](../hydro-disease/evaluate.py) | Transfer learning and split metrics |
| [`export.py`](../hydro-disease/export.py) | Checkpoint export to ONNX |
| [`confusion_matrix.py`](../hydro-disease/confusion_matrix.py) | Optional figure from a selected checkpoint and test folder |
| [Bundled checkpoint](../hydro-disease/models/checkpoints/mobilenetv3_best.pth) and [historical confusion matrix](../hydro-disease/models/confusion_matrix.png) | Artifacts from before the leaf-grouped training pipeline |
