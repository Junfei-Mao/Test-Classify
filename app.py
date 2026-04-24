import json
import os
from typing import Any, Dict, Optional, Tuple

import torch
from flask import Flask, jsonify, render_template, request
from transformers import AutoModelForSequenceClassification, AutoTokenizer

THIS_DIR = os.path.dirname(__file__)
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(THIS_DIR, "model"))
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "9000"))
MAX_LENGTH = 512

app = Flask(__name__)

tokenizer: Optional[AutoTokenizer] = None
model: Optional[AutoModelForSequenceClassification] = None
id2label: Dict[int, str] = {}
model_load_error: Optional[str] = None


def load_model_assets() -> Tuple[Optional[AutoTokenizer], Optional[AutoModelForSequenceClassification], Dict[int, str], Optional[str]]:
    labels_path = os.path.join(MODEL_DIR, "labels.json")
    required_files = [labels_path]

    missing_files = [path for path in required_files if not os.path.exists(path)]
    if missing_files:
        return None, None, {}, f"缺少必要文件: {', '.join(missing_files)}"

    try:
        with open(labels_path, "r", encoding="utf-8") as file_obj:
            labels_info = json.load(file_obj)
        loaded_id2label = {int(key): value for key, value in labels_info.get("id2label", {}).items()}
    except Exception as exc:
        return None, None, {}, f"读取 labels.json 失败: {exc}"

    try:
        loaded_tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        loaded_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        loaded_model.eval()
    except Exception as exc:
        return None, None, loaded_id2label, (
            "模型目录存在，但缺少完整权重或配置无法加载。"
            f" 请确认 `{MODEL_DIR}` 下包含导出的模型文件。原始错误: {exc}"
        )

    return loaded_tokenizer, loaded_model, loaded_id2label, None


def bootstrap() -> None:
    global tokenizer, model, id2label, model_load_error
    tokenizer, model, id2label, model_load_error = load_model_assets()


def predict_text(content: str) -> str:
    if tokenizer is None or model is None:
        raise RuntimeError(model_load_error or "模型尚未加载。")

    inputs = tokenizer(
        content[: MAX_LENGTH - 2],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        outputs = model(**inputs)
        predicted_class_id = outputs.logits.argmax(dim=1).item()

    return id2label.get(predicted_class_id, "未知标签")


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_ready=model is not None and tokenizer is not None,
        model_dir=MODEL_DIR,
        model_error=model_load_error,
        label_count=len(id2label),
    )


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_ready": model is not None and tokenizer is not None,
            "model_dir": MODEL_DIR,
            "label_count": len(id2label),
            "error": model_load_error,
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    content = (payload.get("content") or request.form.get("content") or "").strip()

    if not content:
        return jsonify({"success": False, "error": "`content` 不能为空。"}), 400

    if tokenizer is None or model is None:
        return (
            jsonify(
                {
                    "success": False,
                    "error": model_load_error or "模型尚未加载，请先将导出的模型文件放入 model/ 目录。",
                }
            ),
            503,
        )

    label = predict_text(content)
    return jsonify({"success": True, "label": label, "content_length": len(content)})


@app.route("/model_new", methods=["GET"])
def legacy_predict():
    sample_id = (request.args.get("id") or "").strip()
    content = (request.args.get("content") or "").strip()

    if not content:
        return "content不能为空", 400
    if tokenizer is None or model is None:
        return model_load_error or "模型尚未加载", 503

    label = predict_text(content)
    result = f"{sample_id}\t{label}" if sample_id else label
    print(result)
    return result


bootstrap()


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=True)
