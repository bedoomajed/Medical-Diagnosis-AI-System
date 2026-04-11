from flask import Flask, request, jsonify
from pymongo import MongoClient
import gridfs
import pickle
import numpy as np
import re

app = Flask(__name__)

client = MongoClient("mongodb://localhost:27017/")
db     = client["medical_diagnosis"]
fs     = gridfs.GridFS(db)

print("Loading model...")
meta_doc  = db["models"].find_one({"name": "tfidf_lr_v1"})
meta_data = pickle.loads(fs.get(meta_doc["gridfs_id"]).read())
model     = meta_data["model"]
tfidf     = meta_data["tfidf"]
le        = meta_data["label_encoder"]
print("Model loaded!")

def clean_text(text):
    if not text: return ""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\s\-]", "", text)
    return text.strip()

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model": "tfidf_lr_v1"})

@app.route("/api/conditions", methods=["GET"])
def get_conditions():
    conditions = list(db["conditions"].find({}, {"_id": 0, "condition": 1}))
    return jsonify({"status": "success", "count": len(conditions), "conditions": conditions})

@app.route("/api/preprocess", methods=["POST"])
def preprocess():
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"status": "error", "message": "No text provided"}), 400
    return jsonify({"status": "success", "cleaned": clean_text(data["text"])})

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "symptoms" not in data:
        return jsonify({"status": "error", "message": "No symptoms provided"}), 400
    text  = clean_text(data["symptoms"])
    top_k = data.get("top_k", 5)
    vec   = tfidf.transform([text])
    proba = model.predict_proba(vec)[0]
    top_i = np.argsort(proba)[::-1][:top_k]
    results = []
    for i in top_i:
        name = le.classes_[i]
        doc  = db["conditions"].find_one({"condition": name}, {"_id": 0, "warnings": 1, "recommendations": 1})
        results.append({
            "condition":       name,
            "probability":     round(float(proba[i]) * 100, 2),
            "warnings":        doc.get("warnings", "") if doc else "",
            "recommendations": doc.get("recommendations", "") if doc else ""
        })
    return jsonify({
        "status":      "success",
        "symptoms":    data["symptoms"],
        "age":         data.get("age"),
        "gender":      data.get("gender"),
        "predictions": results
    })

@app.route("/api/models", methods=["GET"])
def get_models():
    models = list(db["models"].find({}, {"_id": 0, "gridfs_id": 0}))
    return jsonify({"status": "success", "models": models})

if __name__ == "__main__":
    app.run(debug=False, port=5000)
