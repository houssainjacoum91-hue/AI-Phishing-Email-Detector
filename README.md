# Phishing Text Classification Demo

This repository is a small, local demonstration of a text classifier. It
trains a simple multinomial Naive Bayes model on a few synthetic examples and
serves a local form with Flask. It is **not** a reliable phishing detector,
email gateway, header analyzer, or security product. It has not been evaluated
on representative real-world mail and must not be used to make security
decisions.

The model is stored as validated JSON. The app does not load pickle files or
accept uploaded model artifacts. The training and holdout examples are
synthetic and deliberately tiny; printed holdout counts are illustrative only,
not a performance claim.

## Scope

This project provides a local text classifier and Flask form. It does not
process email headers, attachments, sender reputation, or real email traffic.

## Requirements

- Python 3.9+
- Flask 3.1+

The classifier, trainer, and tests otherwise use only the Python standard
library. No dependencies are installed by this repository's tests.

## Windows setup and local run

From the repository directory, create and activate a virtual environment, then
install the declared web dependency:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Train a new local model and start the development server:

```powershell
python train.py --output phishing_model.json
python app.py
```

Open `http://127.0.0.1:5000`. The trainer requires an explicit output path and
refuses to overwrite an existing file. The app loads
`phishing_model.json` next to `app.py`; keep that filename for the documented
run command.

![Real phishing demo training output](assets/phishing-terminal.svg)

The Flask development server is for local demonstration only. Do not expose it
to a public network or deploy it as a production service.

## Tests

Run the dependency-free tests with:

```powershell
python -m unittest discover -s tests -v
```

Classifier, JSON-model, training, and input-validation tests run with the
standard library. HTTP route tests run when Flask is already installed; they
are skipped otherwise. Dependencies are not installed automatically.

## Privacy and limitations

Use synthetic text only. Do not paste private or sensitive email into the demo.
The model sees text only; it does not inspect headers, links, sender identity,
attachments, or external reputation feeds. Its labels can be wrong, and the
synthetic examples do not represent real-world performance.
