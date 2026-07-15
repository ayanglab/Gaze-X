# GazeX

## Seeing Through Experts' Eyes: A Foundational Vision-Language Model Trained on Radiologists' Gaze and Reasoning

GazeX is a chest X-ray vision-language foundation model designed to align model reasoning with how radiologists visually inspect medical images. Instead of learning only from image-report pairs, GazeX incorporates radiologists' eye-tracking trajectories and fixation patterns as supervision signals, helping the model learn where experts look, in what order they inspect anatomical regions, and how visual evidence is linked to diagnostic findings.

The project accompanies the article:

> Lee, K., Jing, P., Zhang, Z. et al. *Seeing through experts' eyes: a foundational vision-language model trained on radiologists' gaze and reasoning*. npj Artificial Intelligence, 2026. https://doi.org/10.1038/s44387-026-00136-9

## Highlights

- Trains a radiology-focused vision-language model using expert gaze behavior as a behavioral prior.
- Uses synchronized chest X-ray images, radiology reports, verbal findings, and eye-tracking data.
- Models both spatial attention and temporal inspection order during chest X-ray interpretation.
- Produces interpretable evidence artifacts, including inspection trajectories and finding-linked localized regions.
- Supports clinician-in-the-loop workflows rather than autonomous diagnosis.
- Evaluated on report generation, visual question answering, and visual grounding.

## Motivation

Large-scale vision-language models can generate fluent radiology reports, but clinical usefulness depends on more than text quality. Radiologists follow structured reading workflows, such as systematic inspection of airways, lungs, cardiac structures, diaphragm, external devices, and foreign material. These workflows reduce missed findings and support reliable diagnostic reasoning.

GazeX addresses the gap between conventional image-text learning and expert clinical behavior by learning from radiologists' gaze trajectories. The goal is to make model outputs more accurate, interpretable, and consistent with the way experts inspect chest X-rays.

## Method Overview

GazeX is a 2B-parameter foundation model for chest X-rays built on the Qwen2-Vision-Language architecture. It uses optimized text, vision, and multimodal projection components, and adds gaze-guided learning objectives.

The framework contains three key modules:

| Module | Purpose |
| --- | --- |
| Fine-grained Visual Perception (FVP) | Links radiology findings to gaze-derived clusters, centroids, and bounding boxes so textual findings can be grounded in image regions. |
| Gaze Trajectory Mimicking (GTM) | Trains the model to follow radiologist-like inspection patterns using cluster attention videos and summary attention videos. |
| Sequential Dependency Awareness (SDA) | Shuffles attention video frames and trains the model to recover the correct viewing order, encouraging temporal reasoning over clinical inspection sequences. |

## Gaze-Guided Data Processing

The pretraining pipeline uses the REFLACX dataset, which contains synchronized chest X-ray images, reports, dictated findings, and eye-tracking signals.

Key processing steps:

1. Downsample chest X-ray images and scale gaze coordinates accordingly.
2. Extract fixation points in a 2.5-second window before each verbalized abnormality mention.
3. Convert fixation points into Gaussian attention heatmaps.
4. Apply DBSCAN clustering to identify distinct visual focus regions.
5. Compute cluster centroids and bounding boxes from high-intensity attention areas.
6. Build attention videos that preserve the temporal order of radiologist inspection.
7. Use both per-finding cluster videos and whole-report summary videos for model training.

## Datasets

The paper uses the following public datasets:

| Dataset | Role |
| --- | --- |
| REFLACX | Eye-tracking, reports, and chest X-rays for gaze-guided pretraining. |
| MIMIC-CXR | Chest X-ray report generation and source images for several tasks. |
| IU X-ray | External report generation evaluation. |
| Medical-CXR-VQA | Visual question answering with 780,014 question-answer pairs. |
| MS-CXR | Visual grounding with image-sentence pairs and bounding boxes. |

REFLACX contains 3,032 synchronized eye-tracking and report transcription recordings, covering 2,616 unique frontal chest X-ray images from MIMIC-CXR. The paper uses an approximately 80/20 split, with 2,442 recordings for training and 590 for testing.

## Downstream Tasks

GazeX is evaluated across three clinically relevant tasks:

### Radiology Report Generation

The model generates the `Findings` section of chest X-ray reports. Evaluation uses MIMIC-CXR and IU X-ray with both natural language and clinical metrics.

Reported metrics include:

- BLEU-1 to BLEU-4
- METEOR
- ROUGE-L
- CheXbert F1
- RadGraph-F1
- GREEN

### Visual Question Answering

The model answers fine-grained chest X-ray questions from Medical-CXR-VQA. Questions cover:

- Abnormality
- Presence
- Location
- Severity level
- Type
- View

The paper reports a combined top-1 accuracy of 0.651, with strong performance in abnormality identification and presence detection.

### Visual Grounding

The model localizes textual findings in chest X-ray images using MS-CXR annotations. Evaluation uses:

- mean Intersection over Union (mIoU)
- mean Average Precision (mAP)

The paper reports that GazeX improves over foundation and CLIP-based models by an average of 42% in mIoU and 60% in mAP.

## Reported Results

The article reports that GazeX achieves state-of-the-art or competitive performance across report generation, visual question answering, and visual grounding.

Selected reported results:

| Task | Result |
| --- | --- |
| MIMIC-CXR report generation | BLEU-1: 0.427, ROUGE-L: 0.315, CheXbert F1: 0.460, RadGraph-F1: 0.256, GREEN: 0.293 |
| IU X-ray report generation | BLEU-1: 0.502, ROUGE-L: 0.398 in the fine-tuned setting |
| Medical-CXR-VQA | Combined top-1 accuracy: 0.651 |
| Abnormality identification | Top-1 accuracy: 0.594 |
| Abnormality presence detection | Top-1 accuracy: 0.902 |
| Visual grounding | Average improvement over foundation and CLIP-based models: 42% mIoU and 60% mAP |

The paper also analyzes agreement between GazeX and radiologists' inspection patterns. GazeX achieves moderate spatial agreement with radiologist gaze centroids and high similarity to aggregated radiologist attention maps for several disease categories.

## Directory Structure

```text
.
├── preprocessing_scripts   # Scripts for preprocessing data for model training
├── data                    # Dataset metadata, processed annotations, and task files
├── environments            # Reproducible Python environment setup
├── model_inference         # Model loading and inference scripts
├── quantitative_metrics    # Scripts for evaluating downstream performance
├── LICENSE
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ayanglab/Gaze-X.git
cd Gaze-X
```

### 2. Set Up the Environment

Python dependencies are summarized in the `environments/` directory. Use the provided installation script to create the required environment.

| Installation Script | Python Version |
| --- | --- |
| `gazex_env_installation.sh` | Python 3.10.0 |

Run:

```bash
bash environments/gazex_env_installation.sh
```

## Typical Workflow

### 1. Prepare Data

Use the preprocessing scripts to prepare the datasets required for training and evaluation. The gaze-guided pretraining pipeline expects chest X-ray images, reports, finding timestamps, and eye-tracking fixation records.

```bash
cd preprocessing_scripts
# Run the appropriate preprocessing script for the target dataset.
```

### 2. Run Model Inference

Inference utilities are provided under `model_inference/`.

```bash
cd model_inference
# Run the desired inference script for report generation, VQA, or grounding.
```

### 3. Evaluate Quantitative Metrics

Evaluation scripts are provided under `quantitative_metrics/`.

```bash
cd quantitative_metrics
# Run the metric script matching the downstream task.
```

## Data Availability

The datasets used in the paper are publicly available:

- MIMIC-CXR: https://physionet.org/content/mimic-cxr/2.1.0/
- IU X-ray: https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university
- Medical-CXR-VQA: https://physionet.org/content/medical-cxr-vqa-dataset/1.0.0/
- MS-CXR: https://physionet.org/content/ms-cxr/1.1.0/
- REFLACX: https://physionet.org/content/reflacx-xray-localization/1.0.0/

Please follow the license, credentialing, and data-use requirements of each dataset provider.

## Clinical Use Notice

GazeX is designed as a clinician-in-the-loop research system for interpretable chest X-ray analysis. It is not intended to replace radiologists or to provide autonomous clinical diagnosis. Model outputs should be reviewed and verified by qualified clinicians before any clinical use.

## Limitations

The paper identifies several limitations:

- REFLACX captures controlled reading behavior and may not fully reflect real-world multi-screen comparison with prior studies.
- The training data does not include quantitative fatigue measures, which may affect radiologist eye-movement patterns.
- The current dataset focuses on frontal chest X-rays and does not fully model lateral-view reasoning.
- Zoom-in behavior is only indirectly represented through attention weighting.
- Rare diseases and other imaging modalities such as CT, MRI, and ultrasound remain future work.

## Citation

If you use this repository or build on the GazeX framework, please cite:

```bibtex
@article{lee2026gazex,
  title={Seeing through experts' eyes: a foundational vision-language model trained on radiologists' gaze and reasoning},
  author={Lee, Kinhei and Jing, Peiyuan and Zhang, Zhenxuan and Yang, Yue and Wang, Tao and Marshall, Dominic C. and Fang, Yingying and Yang, Guang},
  journal={npj Artificial Intelligence},
  year={2026},
  doi={10.1038/s44387-026-00136-9}
}
```
