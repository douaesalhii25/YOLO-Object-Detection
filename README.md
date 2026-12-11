# YOLO Object Detection - Comparative Study and Fine-Tuning

## Project Overview

This academic deep learning project compares three YOLO object
detection architectures and investigates the impact of fine-tuning
on detection performance and computational efficiency.

## Models

- YOLOv8n
- YOLO11n
- YOLO26n
- Fine-tuned YOLO26n

## Technologies

- Python
- PyTorch
- Ultralytics YOLO
- Computer Vision
- Matplotlib
- COCO Dataset

## Experimental Configuration

- Evaluation dataset: COCO val2017 subset
- Validation images: 128
- Input resolution: 416 x 416
- Device: CPU
- Fine-tuning epochs: 10
- Training batch size: 4
- Random seed: 42

## Pretrained Model Comparison

| Model | Parameters (M) | Precision | Recall | mAP50 | mAP50-95 | Inference |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 3.157 | 57.22% | 50.47% | 54.73% | 40.24% | 28.74 ms |
| YOLO11n | 2.624 | 57.09% | 52.91% | 53.83% | 39.73% | 31.26 ms |
| YOLO26n | 2.572 | 71.15% | 49.01% | 57.36% | 42.59% | 30.94 ms |

YOLO26n achieved the highest mAP50-95 while using the
smallest number of parameters.

## YOLO26n Fine-Tuning

YOLO26n was fine-tuned for 10 epochs using CPU-based training.

| Metric | Pretrained | Fine-tuned |
|---|---:|---:|
| Precision | 71.15% | 68.61% |
| Recall | 49.01% | 50.18% |
| mAP50 | 57.36% | 56.62% |
| mAP50-95 | 42.59% | 42.14% |
| Inference time | 44.78 ms | 34.02 ms |

## Results Analysis

Fine-tuning improved recall and reduced the measured inference
time by approximately 24%, while precision and mAP slightly
decreased.

The experiment demonstrates the trade-offs between detection
accuracy, model size and computational efficiency.

Inference measurements are specific to the experimental runs
and may vary depending on hardware and runtime conditions.

## Project Structure

- compare_models.py: pretrained model comparison
- train_model.py: YOLO26n fine-tuning
- evaluate_finetuning.py: fine-tuning evaluation
- dataset_for_evaluation.yaml: dataset configuration
- outputs/: pretrained model evaluation results
- training_outputs/: training metrics and curves
- finetuning_comparison/: comparative evaluation results

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Prepare the required COCO dataset and YOLO pretrained weights.
Update the dataset configuration with the appropriate local paths.

```bash
python compare_models.py
python train_model.py
python evaluate_finetuning.py
```

## Limitations

- Limited evaluation subset
- CPU-only experimental environment
- Limited number of fine-tuning epochs
- Results may not generalize to the full COCO benchmark

Future work could include larger independent evaluation datasets,
GPU-based training and hyperparameter optimization.

Datasets, archives and pretrained model weights are excluded
from this repository to reduce its size.

## Author

Douae Salhi

Computer Science and Technology
Southwest Petroleum University

Final Deep Learning Project - 2026

## Experimental Visualizations

### Dataset Class Distribution

![Dataset Distribution](outputs/02_dataset_class_distribution.png)

### Model Performance Comparison

![Model Comparison](outputs/06_model_accuracy_comparison.png)

### Speed and Accuracy Trade-off

![Speed Accuracy Trade-off](outputs/07_speed_accuracy_tradeoff.png)

### Fine-Tuning Training Curves

![Training Results](training_outputs/yolo26n_finetuned/results.png)

### Fine-Tuned Model Confusion Matrix

![Confusion Matrix](training_outputs/yolo26n_finetuned/confusion_matrix_normalized.png)

