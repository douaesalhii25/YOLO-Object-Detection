from pathlib import Path
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent

if __name__ == "__main__":
    model = YOLO(str(BASE / "yolo26n.pt"))

    model.train(
        data=str(BASE / "dataset_for_evaluation.yaml"),
        epochs=10,
        imgsz=416,
        batch=4,
        device="cpu",
        workers=0,
        optimizer="auto",
        pretrained=True,
        seed=42,
        deterministic=True,
        amp=False,
        plots=True,
        save=True,
        project=str(BASE / "training_outputs"),
        name="yolo26n_finetuned",
        exist_ok=False
    )
