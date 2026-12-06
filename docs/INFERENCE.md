# Run and deploy the classifier

[AI overview](../README.md) · [Train and evaluate](TRAINING.md)

## Run locally

Start in the `hydro-disease` directory of your checkout. [Windows quick start](../README.md#quick-start)

Use Python 3.12 on macOS or Linux.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open the local URL printed in the terminal and upload one leaf photo. Gradio shows up to five labels with scores. The app loads its model and labels from the script directory. Keep `disease_detector.onnx.data` beside `disease_detector.onnx`. Set `HYGROW_MODEL_PATH` to the absolute path of another compatible export to try it locally.

## Deploy inference

Create a Gradio Space with `sdk: gradio` and `app_file: app.py` in its README metadata. Copy `app.py`, `class_names.json`, `requirements.txt`, `disease_detector.onnx`, and its `.onnx.data` sidecar when present into the Space root. To serve a newly trained model, upload the new export and its matching sidecar. [Hugging Face Space configuration](https://huggingface.co/docs/hub/spaces-config-reference)

The named Gradio API endpoint is `/predict`. It accepts one image in the `image` input. Set `HYGROW_DISEASE_DETECTION_SPACE` in the HyGrow backend to select a Space in `owner/name` format.

## Inference files

| Path | Purpose |
| --- | --- |
| [`app.py`](../hydro-disease/app.py) and [`class_names.json`](../hydro-disease/class_names.json) | Inference and ordered output labels |
| [`requirements.txt`](../hydro-disease/requirements.txt) and [`requirements-train.txt`](../hydro-disease/requirements-train.txt) | Serving and training dependencies |
| [`disease_detector.onnx`](../hydro-disease/disease_detector.onnx) and [external model data](../hydro-disease/disease_detector.onnx.data) | Bundled model files used for inference |
