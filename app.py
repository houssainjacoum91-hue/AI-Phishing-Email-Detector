from pathlib import Path

from classifier import load_model


MAX_EMAIL_CHARS = 10000
RESULTS = {0: "Demonstration label: legitimate-like", 1: "Demonstration label: phishing-like"}

HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Phishing text demo</title></head>
<body>
  <h1>Phishing text demo</h1>
  <p>This toy model is not a security product. Do not rely on it to judge real email.</p>
  <form method="post">
    <label for="email">Synthetic email text</label><br>
    <textarea id="email" name="email" rows="8" cols="70" maxlength="{{ max_chars }}"></textarea><br>
    <button type="submit">Classify demonstration text</button>
  </form>
  {% if error %}<p role="alert">{{ error }}</p>{% endif %}
  {% if prediction %}<p role="status">{{ prediction }}</p>{% endif %}
</body>
</html>
"""


def validate_submission(model, email):
    if not isinstance(email, str) or not email.strip():
        return None, "Enter text before submitting."
    if len(email) > MAX_EMAIL_CHARS:
        return None, "Text is too long; the maximum is 10000 characters."
    label = model.predict(email)
    return RESULTS[label], None


def create_app(model_path=None):
    if model_path is None:
        model_path = Path(__file__).with_name("phishing_model.json")
    model_path = Path(model_path)
    try:
        model = load_model(model_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Model file is missing at {!s}. Train one with "
            "`python train.py --output phishing_model.json`.".format(model_path)
        ) from exc

    try:
        from flask import Flask, render_template_string, request
    except ImportError as exc:
        raise RuntimeError(
            "Flask is required to run the web interface. Install the declared "
            "dependencies with `python -m pip install -r requirements.txt`."
        ) from exc

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_EMAIL_CHARS * 4 + 4096

    @app.route("/", methods=["GET", "POST"])
    def home():
        prediction = None
        error = None
        status = 200
        if request.method == "POST":
            prediction, error = validate_submission(
                model, request.form.get("email", "")
            )
            if error:
                status = 400
        return (
            render_template_string(
                HTML_TEMPLATE,
                error=error,
                max_chars=MAX_EMAIL_CHARS,
                prediction=prediction,
            ),
            status,
        )

    @app.errorhandler(413)
    def request_too_large(_error):
        return (
            render_template_string(
                HTML_TEMPLATE,
                error="Request body is too large.",
                max_chars=MAX_EMAIL_CHARS,
                prediction=None,
            ),
            413,
        )

    return app


if __name__ == "__main__":
    try:
        application = create_app()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc))
    application.run(debug=False)
