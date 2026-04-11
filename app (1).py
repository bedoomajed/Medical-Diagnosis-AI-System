
from flask import Flask, request, jsonify
from pymongo import MongoClient
import gridfs
import pickle
import numpy as np
import torch
import torch.nn as nn
import re
import io
from transformers import AutoTokenizer, AutoModel

app = Flask(__name__)

# MongoDB
client = MongoClient("mongodb://localhost:27017/")
db     = client["medical_diagnosis"]
fs     = gridfs.GridFS(db)

MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
MAX_LEN    = 128

class BERTClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.bert    = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(0.3)
        self.fc      = nn.Linear(768, num_classes)
    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return self.fc(self.dropout(cls))

print("Loading BERT...")
meta_doc       = db["models"].find_one({"name": "bert_v1"})
meta_data      = pickle.loads(fs.get(meta_doc["gridfs_id"]).read())
le             = meta_data["label_encoder"]
bert_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model     = BERTClassifier(len(le.classes_))
weights_bytes  = fs.find_one({"filename": "bert_v1_weights.pt"}).read()
bert_model.load_state_dict(torch.load(io.BytesIO(weights_bytes), map_location="cpu"))
bert_model.eval()
print("BERT loaded!")

def clean_text(text):
    if not text: return ""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\s\-]", "", text)
    return text.strip()

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model": "bert_v1"})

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

    enc = bert_tokenizer(
        text, max_length=MAX_LEN,
        padding="max_length", truncation=True, return_tensors="pt"
    )
    with torch.no_grad():
        probs = torch.softmax(
            bert_model(enc["input_ids"], enc["attention_mask"]), dim=1
        ).numpy()[0]

    top_i   = np.argsort(probs)[::-1][:top_k]
    results = []
    for i in top_i:
        name = le.classes_[i]
        doc  = db["conditions"].find_one({"condition": name}, {"_id": 0, "warnings": 1, "recommendations": 1})
        results.append({
            "condition":       name,
            "probability":     round(float(probs[i]) * 100, 2),
            "warnings":        doc.get("warnings", "")        if doc else "",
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
