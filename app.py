from flask import Flask, render_template, request, jsonify
from model import load_models

app = Flask(__name__, static_folder="public/static")
models = load_models()

@app.route("/")
def index():
    return render_template("index.html")

@app.get("/api/overview")
def overview():
    return jsonify(models.overview())

@app.get("/api/dataset")
def dataset():
    limit = request.args.get("limit", default=150, type=int)
    return jsonify(models.dataset_rows(limit=max(1, min(limit, 150))))

@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    try:
        features = [float(payload[k]) for k in (
            "sepal_length", "sepal_width", "petal_length", "petal_width"
        )]
        if any(v <= 0 for v in features):
            raise ValueError("Semua ukuran harus lebih besar dari 0.")
        k = int(payload.get("k", models.best_k))
        if k < 1 or k > 25 or k % 2 == 0:
            raise ValueError("Nilai K harus bilangan ganjil antara 1 dan 25.")
        trees = int(payload.get("trees", models.rf_search.best_params_["n_estimators"]))
        if trees < 10 or trees > 500:
            raise ValueError("Jumlah pohon harus antara 10 dan 500.")
        return jsonify(models.predict(features, k=k, trees=trees))
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

@app.get("/api/evaluation")
def evaluation():
    return jsonify(models.evaluation())

if __name__ == "__main__":
    app.run(debug=True)
