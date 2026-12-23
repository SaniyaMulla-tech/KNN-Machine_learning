import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "knn.pkl", "rb") as f:
    model = pickle.load(f)

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Placement Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@400;600;800&display=swap" rel="stylesheet">
<style>
  * { box-sizing: border-box; margin: 0; }
  body { font-family: 'Bricolage Grotesque', system-ui, sans-serif; background: #14305c; color: #14305c;
         min-height: 100vh; display: grid; place-items: center; padding: 20px; }
  main { width: 100%; max-width: 860px; display: grid; grid-template-columns: 1fr 1fr;
         background: #fff; border-radius: 20px; overflow: hidden; }
  section { padding: 40px; }
  h1 { font-size: 2.6rem; line-height: 1.05; font-weight: 800; margin-bottom: 14px; }
  p { line-height: 1.55; }
  label { display: block; font-weight: 600; margin: 24px 0 6px; }
  input { width: 100%; font: inherit; font-size: 1.3rem; padding: 12px 14px; color: inherit;
          border: 2px solid #c9d3e6; border-radius: 10px; }
  input:focus, button:focus-visible { outline: 3px solid #ffb703; outline-offset: 2px; }
  button { width: 100%; margin-top: 28px; padding: 15px; font: inherit; font-weight: 800; cursor: pointer;
           background: #ffb703; color: #14305c; border: 0; border-radius: 10px; }
  .result { display: flex; flex-direction: column; justify-content: center; text-align: center;
            background: #e8eefb; }
  .result.yes { background: #d8f3dc; }
  .result.no { background: #ffe3e0; }
  .verdict { font-size: 2.4rem; font-weight: 800; margin-bottom: 18px; }
  .dots { display: flex; justify-content: center; gap: 12px; margin-bottom: 14px; }
  .dot { width: 34px; height: 34px; border-radius: 50%; border: 3px solid #14305c; }
  .dot.on { background: #14305c; }
  @media (max-width: 680px) { main { grid-template-columns: 1fr; } section { padding: 28px; } }
</style>
</head>
<body>
<main>
  <section>
    <h1>Will you get placed?</h1>
    <p>Enter your scores to compare them with similar students.</p>
    <form method="post">
      <label for="cgpa">CGPA (0 to 10)</label>
      <input id="cgpa" name="cgpa" type="number" step="0.01" min="0" max="10" value="{{ cgpa }}" required>
      <label for="iq">IQ</label>
      <input id="iq" name="iq" type="number" step="1" min="0" max="300" value="{{ iq }}" required>
      <button type="submit">Check placement</button>
    </form>
  </section>
  <section class="result {% if result is not none %}{{ 'yes' if result == 1 else 'no' }}{% endif %}" aria-live="polite">
    {% if error %}
      <p>{{ error }}</p>
    {% elif result is none %}
      <p>Your result will appear here.</p>
    {% else %}
      <div class="verdict">{{ 'Likely placed' if result == 1 else 'Not likely placed' }}</div>
      <div class="dots" aria-hidden="true">
        {% for i in range(total) %}<span class="dot {{ 'on' if i < placed }}"></span>{% endfor %}
      </div>
      <p>{{ placed }} of the {{ total }} most similar students were placed.</p>
    {% endif %}
  </section>
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    cgpa = request.form.get("cgpa", "")
    iq = request.form.get("iq", "")
    result, placed, error = None, 0, None
    total = model.n_neighbors

    if request.method == "POST":
        try:
            c, q = float(cgpa), float(iq)
            if not (0 <= c <= 10 and 0 <= q <= 300):
                raise ValueError
            data = pd.DataFrame([[c, q]], columns=["cgpa", "iq"])
            result = int(model.predict(data)[0])
            placed = round(model.predict_proba(data)[0][1] * total)
        except ValueError:
            error = "Enter a CGPA from 0 to 10 and an IQ from 0 to 300."

    return render_template_string(PAGE, cgpa=cgpa, iq=iq, result=result,
                                  placed=placed, total=total, error=error)


if __name__ == "__main__":
    app.run(debug=True)
