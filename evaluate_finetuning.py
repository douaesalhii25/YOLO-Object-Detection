from pathlib import Path
from ultralytics import YOLO
import json

BASE = Path(__file__).resolve().parent

models = {
    "pretrained": BASE / "yolo26n.pt",
    "finetuned": BASE / "training_outputs/yolo26n_finetuned/weights/best.pt"
}

results = []

if __name__ == "__main__":
    for name, weights in models.items():
        model = YOLO(str(weights))

        metrics = model.val(
            data=str(BASE / "dataset_for_evaluation.yaml"),
            split="val",
            imgsz=416,
            batch=1,
            device="cpu",
            workers=0,
            plots=True,
            project=str(BASE / "finetuning_comparison"),
            name=name,
            exist_ok=False
        )

        results.append({
            "model": name,
            "precision": round(float(metrics.box.mp), 5),
            "recall": round(float(metrics.box.mr), 5),
            "mAP50": round(float(metrics.box.map50), 5),
            "mAP50_95": round(float(metrics.box.map), 5),
            "inference_ms": round(
                float(metrics.speed["inference"]), 3
            )
        })

    output = BASE / "finetuning_comparison" / "comparison.json"
    output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
