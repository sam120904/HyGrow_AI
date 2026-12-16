# Contributing to HyGrow AI

Read the [code of conduct](CODE_OF_CONDUCT.md) and [reuse terms](LICENSE). For changes that require copying or modifying project material, obtain written permission first. You can report a problem or suggest an improvement through GitHub Issues. Report suspected vulnerabilities [privately](SECURITY.md).

Read the [inference guide](docs/INFERENCE.md) and [training guide](docs/TRAINING.md). Identify the affected stage, such as preprocessing, prediction or label mapping. Keep training data and credentials out of the repository.

## Check the change

1. Follow [Quick start](README.md#quick-start) with Python 3.12 in `hydro-disease/`. Install the dependencies for the stage you are changing in a virtual environment.
2. For an inference change, run `python app.py` locally. Try a permitted sample, an unsupported input and a malformed upload. Check that label order matches `class_names.json`.
3. For model changes, document dataset revision, split method, evaluation command and per-class results. Keep photos of the same leaf in one split. Describe any limitations on field photos.
4. For an export change, compare predictions on the same inputs before and after export. Identify any steps you could not run.

## Submit for review

Keep each change focused. Explain the user impact, how to verify it and any checks still pending. Credit sources and confirm that you have permission to contribute the files. Remove access tokens, private data links, personal images, image location metadata, and customer details before sharing evidence.
