"""Deep Learning Final Project — YOLO object detection comparison.

Compare COCO-pretrained YOLOv8n, YOLO11n, and YOLO26n on 128 images
from the COCO val2017 split, via Lightly's curated COCO128 YOLO archive.

Run: python compare_models.py
Outputs: outputs/ (all numbers and figures are from this actual run)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

DATASET_URL = (
    'https://github.com/lightly-ai/coco128_yolo/releases/download/v0.0.3/object_detection.zip'
)
MODELS = ('yolov8n.pt', 'yolo11n.pt', 'yolo26n.pt')
BASE = Path(__file__).resolve().parent


def fetch_dataset(root: Path) -> tuple[Path, Path]:
    """Download separated train and validation images; compare on val only."""
    import yaml
    dataset = root / 'object_detection'
    yaml_file = dataset / 'config.yaml'
    archive = root / 'object_detection.zip'
    if not yaml_file.is_file():
        if not archive.exists():
            print('Downloading COCO validation subset (Lightly COCO128) ...', flush=True)
            try:
                request = urllib.request.Request(
                    DATASET_URL,
                    headers={'User-Agent': 'Mozilla/5.0 (student research project)'},
                )
                with urllib.request.urlopen(request, timeout=180) as resp, archive.open('wb') as out:
                    shutil.copyfileobj(resp, out)
            except Exception as exc:
                archive.unlink(missing_ok=True)
                raise RuntimeError(
                    'Could not download the dataset automatically. Open this URL in your browser:\n'
                    + DATASET_URL + '\nDownload object_detection.zip and place it next to compare_models.py, '
                    'then run the script again.\nCause: ' + str(exc)
                ) from exc
        print('Extracting object_detection.zip ...', flush=True)
        with zipfile.ZipFile(archive) as z:
            # Only extract safe, relative paths.
            for member in z.infolist():
                destination = (root / member.filename).resolve()
                if not destination.is_relative_to(root.resolve()):
                    raise RuntimeError('Unsafe path in downloaded zip: ' + member.filename)
            z.extractall(root)
    if not yaml_file.exists():
        raise RuntimeError('Dataset was extracted but object_detection/config.yaml was not found.')
    val_dir = dataset / 'images' / 'val2017'
    val_label_dir = dataset / 'labels' / 'val2017'
    if not val_dir.exists() or not val_label_dir.exists():
        raise RuntimeError('Missing validation images or annotations in dataset.')
    val_images = sorted(p for p in val_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not val_images:
        raise RuntimeError('No validation images found.')
    cfg = yaml.safe_load(yaml_file.read_text(encoding='utf-8'))
    cfg['path'] = dataset.resolve().as_posix()
    eval_yaml = root / 'dataset_for_evaluation.yaml'
    eval_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8')
    print(f'Validation dataset: {len(val_images)} images, separate from the dataset train split.')
    return eval_yaml, val_dir


def plot_data(data_yaml: Path, val_dir: Path, out_dir: Path) -> list[Path]:
    """Dataset previews and distribution, from actual labels."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw, ImageOps
    import yaml
    cfg = yaml.safe_load(data_yaml.read_text(encoding='utf-8'))
    names = cfg['names']
    names = {int(k): v for k, v in names.items()}
    files = sorted([p for p in val_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
    counts: Counter[int] = Counter()
    labels_dir = val_dir.parent.parent / 'labels' / 'val2017'
    for img in files:
        label_path = labels_dir / (img.stem + '.txt')
        if label_path.exists():
            for line in label_path.read_text(encoding='utf-8').splitlines():
                parts = line.split()
                if parts:
                    counts[int(parts[0])] += 1
    if counts:
        top = counts.most_common(12)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar([names[k] for k, _ in top], [v for _, v in top], color='#4472C4')
        ax.set_ylabel('Annotated objects')
        ax.set_title('COCO validation subset: top annotated object categories')
        ax.tick_params(axis='x', rotation=45)
        fig.tight_layout()
        fig.savefig(out_dir / '02_dataset_class_distribution.png', dpi=180)
        plt.close(fig)
    examples = files[:6]
    panels = []
    for img_path in examples:
        with Image.open(img_path) as source:
            image = source.convert('RGB')
        image.thumbnail((450, 300))
        cv = Image.new('RGB', (480, 340), 'white')
        x_off = (480 - image.width) // 2
        y_off = 8
        cv.paste(image, (x_off, y_off))
        draw = ImageDraw.Draw(cv)
        labels = labels_dir / (img_path.stem + '.txt')
        for label_line in labels.read_text(encoding='utf-8').splitlines() if labels.exists() else []:
            pieces = label_line.split()
            if len(pieces) < 5:
                continue
            cls, xc, yc, w, h = map(float, pieces[:5])
            x1 = x_off + (xc - w / 2) * image.width
            y1 = y_off + (yc - h / 2) * image.height
            x2 = x_off + (xc + w / 2) * image.width
            y2 = y_off + (yc + h / 2) * image.height
            draw.rectangle((x1, y1, x2, y2), outline='#d90000', width=2)
            draw.text((x1, max(0, y1 - 13)), names.get(int(cls), str(int(cls))), fill='#d90000')
        draw.text((12, 318), f'Ground truth: {img_path.name}', fill='black')
        panels.append(cv)
    montage = Image.new('RGB', (480 * 3, 340 * 2), 'white')
    for i, panel in enumerate(panels):
        montage.paste(panel, ((i % 3) * 480, (i // 3) * 340))
    montage.save(out_dir / '01_ground_truth_examples.png')
    return examples


def model_prediction(model, image: Path, dest: Path, image_size: int, device: str):
    import cv2
    pred = model.predict(
        source=str(image), imgsz=image_size, conf=0.25, device=device,
        save=False, verbose=False,
    )[0]
    cv2.imwrite(str(dest), pred.plot())


def plot_results(all_metrics: list[dict], out_dir: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [r['model'] for r in all_metrics]
    x = list(range(len(names)))
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.21
    for i, (metric, label) in enumerate([
        ('mAP50_95', 'mAP@50:95'), ('mAP50', 'mAP@50'),
        ('precision', 'Precision'), ('recall', 'Recall'),
    ]):
        ax.bar([v + (i - 1.5) * width for v in x],
               [r[metric] for r in all_metrics], width, label=label)
    ax.set_xticks(x, names)
    ax.set_ylabel('Score (0–1)')
    ax.set_ylim(0, 1)
    ax.set_title('Object detection comparison: identical validation subset')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / '06_model_accuracy_comparison.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in all_metrics:
        ax.scatter([r['inference_ms_per_image']], [r['mAP50_95']], s=110, label=r['model'])
        ax.annotate(r['model'], (r['inference_ms_per_image'], r['mAP50_95']),
                    xytext=(5, 5), textcoords='offset points')
    ax.set_xlabel('Validation inference time per image (ms, lower is better)')
    ax.set_ylabel('mAP@50:95 (higher is better)')
    ax.set_title('Accuracy vs measured inference time on this computer')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / '07_speed_accuracy_tradeoff.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Compare YOLOv8n, YOLO11n, YOLO26n object detectors')
    parser.add_argument('--imgsz', type=int, default=416,
                        help='Resolution used for every model (default: 416 for CPU)')
    parser.add_argument('--device', default='cpu', help='cpu or e.g. 0 for NVIDIA GPU')
    parser.add_argument('--models', nargs='+', default=list(MODELS))
    args = parser.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit('Install dependencies first: python -m pip install -r requirements.txt') from exc
    out_dir = BASE / 'outputs'
    out_dir.mkdir(exist_ok=True)
    data_yaml, val_dir = fetch_dataset(BASE)
    sample_images = plot_data(data_yaml, val_dir, out_dir)
    import torch
    print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__)
    print('Device:', args.device, '| Input size:', args.imgsz)
    print('Models:', ', '.join(args.models))
    metrics_rows = []
    prediction_files = []
    for index, filename in enumerate(args.models, start=1):
        name = Path(filename).stem
        print(f'\n======== {index}/{len(args.models)}: {name} ========', flush=True)
        model = YOLO(filename)  # downloads pretrained official model weights automatically
        model_dir = out_dir / f'val_{name}'
        # Pretrained COCO models; these small-val measurements are for comparison, not training.
        result = model.val(
            data=str(data_yaml), split='val', imgsz=args.imgsz,
            batch=1, device=args.device, workers=0,
            plots=True, project=str(out_dir), name=f'val_{name}', exist_ok=True,
            verbose=False,
        )
        row = {
            'model': name,
            'parameters_millions': round(sum(p.numel() for p in model.model.parameters()) / 1e6, 3),
            'precision': round(float(result.box.mp), 5),
            'recall': round(float(result.box.mr), 5),
            'mAP50': round(float(result.box.map50), 5),
            'mAP50_95': round(float(result.box.map), 5),
            'inference_ms_per_image': round(float(result.speed.get('inference', float('nan'))), 3),
        }
        metrics_rows.append(row)
        print(json.dumps(row, indent=2))
        # The same exact image is used for all three model predictions.
        dest = out_dir / f'{index+2:02d}_{name}_prediction.png'
        model_prediction(model, sample_images[0], dest, args.imgsz, args.device)
        prediction_files.append(dest)
    plot_results(metrics_rows, out_dir)
    try:
        from PIL import Image, ImageDraw
        images = [Image.open(out_dir / '01_ground_truth_examples.png').convert('RGB')]
        # Combine model predictions for an easy-to-explain qualitative figure.
        panels = []
        for name, path in [('Ground truth', sample_images[0])]:
            pass
        for idx, dest in enumerate(prediction_files):
            with Image.open(dest) as im:
                panel = im.convert('RGB')
            panel.thumbnail((540, 380))
            cv = Image.new('RGB', (560, 430), 'white')
            cv.paste(panel, ((560-panel.width)//2, 25))
            ImageDraw.Draw(cv).text((15, 405), args.models[idx], fill='black')
            panels.append(cv)
        full = Image.new('RGB', (560*len(panels), 430), 'white')
        for i, panel in enumerate(panels):
            full.paste(panel, (i*560, 0))
        full.save(out_dir / '08_side_by_side_predictions.png')
    except Exception as exc:
        print('Warning: could not create optional prediction collage:', exc)
    with (out_dir / '09_model_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_rows[0]))
        writer.writeheader()
        writer.writerows(metrics_rows)
    best = max(metrics_rows, key=lambda r: (r['mAP50_95'], -r['inference_ms_per_image']))
    result_json = {
        'evaluation_note': 'Independent COCO val2017 subset (128 images); all models COCO-pretrained, no retraining in this comparison',
        'dataset': 'Lightly COCO128 object detection, val2017 split',
        'validation_images': len(list(val_dir.glob('*.jpg'))),
        'input_size': args.imgsz,
        'device': args.device,
        'models': metrics_rows,
        'best_by_map50_95': best['model'],
    }
    (out_dir / '10_summary.json').write_text(json.dumps(result_json, indent=2), encoding='utf-8')
    summary = [
        'DEEP LEARNING FINAL PROJECT — OBJECT DETECTION',
        'Models: ' + ', '.join(args.models),
        'Dataset: Lightly COCO128, 128 images from COCO val2017 (different from train2017)',
        'Protocol: compare pretrained detectors without additional training.',
        'Image size: ' + str(args.imgsz),
        '',
        'MEASURED RESULTS (DO NOT ALTER)',
    ]
    for row in metrics_rows:
        summary.append(
            f"{row['model']}: mAP50-95={row['mAP50_95']:.4f}, mAP50={row['mAP50']:.4f}, "
            f"precision={row['precision']:.4f}, recall={row['recall']:.4f}, "
            f"inference={row['inference_ms_per_image']:.2f} ms/image"
        )
    summary += [
        '', 'BEST BY mAP50-95: ' + best['model'],
        'LIMITATIONS: 128 validation images is a small sample; no model fine-tuning was performed;',
        'CPU inference time can vary by hardware and background applications.',
        'Do not claim that these results generalize to all COCO data.',
    ]
    (out_dir / '11_summary_for_report.txt').write_text('\n'.join(summary), encoding='utf-8')
    print('\n' + '\n'.join(summary))
    print('\nSUCCESS. Figures, predictions and metrics are in:', out_dir)
    print('Send the PNG images and 11_summary_for_report.txt for your Word research report.')


if __name__ == '__main__':
    main()
