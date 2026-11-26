# 🔍 RealTrace AI

### A Generalizable Forensic Intelligence Framework for Authenticity Verification of AI-Generated Visual Content

[🌐 **View Live Project**](https://realtrace-ai.streamlit.app/)

---

## 📌 Overview

**RealTrace AI** is an AI-powered forensic intelligence framework designed to analyze digital images and estimate whether an image is **REAL or AI-GENERATED**.

The project focuses not only on image classification but also on **cross-generator generalization, robustness, explainability, and digital forensic analysis**.

RealTrace AI combines deep-learning-based detection with cross-generator evaluation, degradation robustness testing, Grad-CAM explainability, FFT/DCT frequency-domain analysis, and automated forensic reporting through an interactive Streamlit web application.

> **Note:** RealTrace AI is intended as a forensic decision-support system. Its predictions and visualizations should be treated as supporting evidence rather than definitive proof of image authenticity.

---

## 🌐 Live Application

The deployed application is available at:

[🚀 **Launch RealTrace AI**](https://realtrace-ai.streamlit.app/)

Users can upload an image and receive:

- Real vs AI-generated prediction
- Model confidence score
- Real and AI-generated probabilities
- Grad-CAM visualization
- FFT frequency-domain visualization
- DCT frequency-domain visualization
- Downloadable forensic PDF report

---

## ✨ Key Features

### 🤖 AI-Generated Image Detection

RealTrace AI performs binary image classification between:

- **REAL**
- **AI_GENERATED**

Multiple deep-learning architectures are implemented and evaluated to study detection performance.

### 🧠 Multiple Detection Models

The framework includes five trained detection models:

| Model | Description |
|---|---|
| Baseline CNN | Custom convolutional neural network baseline |
| ResNet18 | Residual learning-based architecture |
| EfficientNet-B0 Original | ImageNet-pretrained transfer-learning model |
| EfficientNet-B0 Generalized | Fine-tuned model focused on improving generalization |
| EfficientNet-B0 Robust | Robustness-aware model trained with image corruption augmentation |

**EfficientNet-B0 Robust is the recommended model** in the current application.

### 🔄 Cross-Generator Generalization

The framework evaluates whether a detector trained using images from known generators can identify AI-generated images produced by generators excluded from training.

A held-out generator evaluation strategy is used to investigate generalization beyond familiar image-generation distributions.

### 🛡️ Robustness-Aware Training and Evaluation

RealTrace AI includes a robustness-aware EfficientNet-B0 model.

The model is initialized from the generalized checkpoint and fine-tuned using corruption-based data augmentation.

The transformations include:

- JPEG compression
- Image resizing and downsampling
- Gaussian noise
- Gaussian blur

The objective is to improve detection performance when images undergo common real-world processing operations.

### 🔬 Frequency-Domain Forensics

RealTrace AI provides two frequency-domain representations.

**Fast Fourier Transform (FFT)**

Used to visualize the spatial-frequency characteristics of an uploaded image.

**Discrete Cosine Transform (DCT)**

Used to inspect frequency-domain characteristics relevant to image representation and compression analysis.

These visualizations provide additional forensic context and are not treated as independent proof of authenticity.

### 🔥 Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) is integrated to visualize image regions that contributed strongly to the model's prediction.

The resulting heatmap and overlay provide a visual explanation of the model's classification behavior.

> Grad-CAM indicates regions influencing the model's prediction. It does not identify every manipulated pixel or prove that a particular region is fake.

### 📄 Automated Forensic Reporting

Users can generate and download a PDF forensic analysis report containing:

- Classification result
- Confidence score
- Selected model information
- Real probability
- AI-generated probability
- Original image
- Grad-CAM visualization
- FFT visualization
- DCT visualization
- Forensic interpretation disclaimer

---

## 🏗️ System Architecture

```text
                  ┌──────────────────────┐
                  │      Input Image     │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │    Preprocessing     │
                  │ RGB / Resize /       │
                  │ Normalization        │
                  └──────────┬───────────┘
                             │
                             ▼
              ┌──────────────────────────────┐
              │     Deep Learning Detector   │
              │                              │
              │       Baseline CNN           │
              │       ResNet18               │
              │       EfficientNet-B0        │
              │       Generalized Model      │
              │       Robust Model           │
              └──────────────┬───────────────┘
                             │
                ┌────────────┼─────────────┐
                │            │             │
                ▼            ▼             ▼
           Prediction    Grad-CAM      Forensic
           & Probabilities             Analysis
                                       FFT / DCT
                │            │             │
                └────────────┼─────────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │     Streamlit UI     │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │   Forensic PDF       │
                  │      Report          │
                  └──────────────────────┘
```

---

## 🧰 Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Computer Vision | TorchVision |
| Neural Network Architectures | CNN, ResNet18, EfficientNet-B0 |
| User Interface | Streamlit |
| Dataset Processing | Hugging Face Datasets |
| Model Hosting | Hugging Face Hub |
| Image Processing | Pillow, OpenCV |
| Numerical Processing | NumPy |
| Frequency Analysis | SciPy |
| Machine Learning Metrics | Scikit-learn |
| Data Processing | Pandas |
| Explainable AI | Grad-CAM |
| Report Generation | ReportLab |
| Version Control | Git and GitHub |
| GPU Acceleration | NVIDIA CUDA |
| Deployment | Streamlit Community Cloud |

---

## 📊 Dataset

The primary dataset used in the project is **Tiny-GenImage**, a computationally manageable subset of the GenImage benchmark.

It contains real and AI-generated images from multiple generative-model families.

The generators represented include:

- ADM
- BigGAN
- GLIDE
- Midjourney
- Stable Diffusion 1.4
- Stable Diffusion 1.5
- VQDM
- Wukong

### Unseen-Generator Evaluation

Wukong is excluded from training and validation and reserved for unseen-generator testing.

This evaluation strategy investigates whether the trained detector can generalize to images generated by a source not encountered during training.

### Modern Supplementary Dataset

A supplementary dataset is also used for generalization experiments, containing images from:

- SDXL
- Stable Diffusion 3
- DALL-E 3
- Midjourney V6
- Defactify Real

The supplementary dataset is used to explore model adaptation to additional modern image sources.

> Large datasets are not stored directly in this GitHub repository.

---

## 🧠 Model Development

RealTrace AI follows a multi-stage model development process.

### 1. Baseline Model Development

A custom CNN is implemented to establish an initial binary classification benchmark.

### 2. Transfer Learning

ResNet18 and EfficientNet-B0 are implemented using pretrained ImageNet weights.

The classification layers are adapted for two-class image classification.

### 3. Generalization Fine-Tuning

The original EfficientNet-B0 checkpoint is fine-tuned using supplementary image data to investigate performance across additional image sources.

### 4. Robustness-Aware Fine-Tuning

The generalized checkpoint is used as the initialization for robustness-aware training.

Corruption-based augmentation is introduced to improve resistance to:

- JPEG compression
- Resizing and downsampling
- Gaussian noise
- Gaussian blur

The resulting checkpoint is named:

`efficientnet_b0_robust.pt`

---

## 📈 Evaluation Metrics

RealTrace AI evaluates model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The evaluation process includes:

### Seen-Generator Evaluation

Tests model performance on image distributions represented during training and development.

### Unseen-Generator Evaluation

Tests the ability of the detector to generalize to a held-out AI image generator.

### Cross-Generator Evaluation

Measures detection performance across different image-generation sources.

### Robustness Evaluation

Measures model behavior after image transformations and degradations, including JPEG compression, resizing, Gaussian noise, and Gaussian blur.

### Experimental Results

The following results were obtained on the held-out Wukong test set:

| Model | Accuracy | AI-Class F1 |
|---|---:|---:|
| EfficientNet-B0 Original | 89.78% | 75.99% |
| EfficientNet-B0 Generalized | 90.13% | 78.53% |
| EfficientNet-B0 Robust | 89.24% | **78.70%** |

**Robustness comparison – AI-class F1-score:**

| Test Condition | Original | Generalized | Robust |
|---|---:|---:|---:|
| Clean | 76.2% | 78.4% | **78.7%** |
| JPEG Compression | 30.4% | 65.6% | **69.3%** |
| Resizing | 36.6% | 36.5% | **52.6%** |
| Noise | 41.0% | 40.0% | **66.5%** |
| Blur | 39.6% | 42.4% | **62.8%** |

These results indicate improved AI-class F1 under the tested image corruption conditions following robustness-aware fine-tuning.

> The Wukong evaluation set was held out from training and validation but was used for development comparisons. These results should therefore be interpreted as diagnostic evaluation results, not as an untouched final benchmark. Results are specific to the evaluated datasets and conditions.

---

## 📁 Project Structure

```text
RealTrace-AI/
│
├── app/
│   └── app.py
│
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── inference/
│   ├── explainability/
│   ├── forensics/
│   └── reporting/
│
├── experiments/
│   ├── training/
│   ├── evaluation/
│   ├── cross_generator/
│   └── robustness/
│
├── checkpoints/
│
├── scripts/
│   └── download_models.py
│
├── reports/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# 🚀 Installation and Setup

Follow these instructions to install and run RealTrace AI locally.

## Prerequisites

- Python installed on your system.
- Git installed on your system.
- Internet connection for dependency installation and model downloads.
- Sufficient disk space for the application dependencies and model checkpoints.

## 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RealTrace-AI
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the actual GitHub repository URL.

## 2. Create a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Upgrade pip

```bash
python -m pip install --upgrade pip
```

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## 5. Download Trained Model Checkpoints

Run the model download script:

```bash
python scripts/download_models.py
```

The script downloads the trained checkpoints from the RealTrace AI Hugging Face repository.

**Hugging Face Repository:**

[Durgjeet/RealTrace-AI](https://huggingface.co/Durgjeet/RealTrace-AI)

The following five checkpoints are required:

```text
checkpoints/
│
├── baseline_best.pt
├── resnet18_best.pt
├── efficientnet_b0_best.pt
├── efficientnet_b0_generalized.pt
└── efficientnet_b0_robust.pt
```

### Available Models

| Model | Checkpoint |
|---|---|
| Baseline CNN | baseline_best.pt |
| ResNet18 | resnet18_best.pt |
| EfficientNet-B0 Original | efficientnet_b0_best.pt |
| EfficientNet-B0 Generalized | efficientnet_b0_generalized.pt |
| EfficientNet-B0 Robust | efficientnet_b0_robust.pt |

> Ensure that the download script includes all five checkpoint filenames and that all files are successfully downloaded before launching the application.

## 6. Run the Application

From the project root directory, execute:

```bash
streamlit run app/app.py
```

The application will start and provide a local URL, typically:

```text
http://localhost:8501
```

Open the URL in your browser to access RealTrace AI.

---

## 🖥️ Application Workflow

```text
       Upload Image
            │
            ▼
    Select Detection Model
            │
            ▼
       Analyze Image
            │
            ▼
   REAL / AI-GENERATED
        Prediction
            │
            ▼
   Confidence & Probabilities
            │
            ▼
     Grad-CAM Explanation
            │
            ▼
    FFT + DCT Forensic Analysis
            │
            ▼
   Download PDF Forensic Report
```

---

## ⚠️ Limitations

AI-generated image detection remains an evolving research problem.

RealTrace AI may encounter difficulties when analyzing:

- Images from previously unseen generators.
- Highly photorealistic AI-generated images.
- Images heavily modified after generation.
- Images from newer generation models.
- Images whose distributions differ substantially from the training data.

Additional considerations:

- Softmax confidence scores do not necessarily represent calibrated probabilities.
- Grad-CAM provides approximate explanations of model behavior.
- FFT and DCT visualizations do not independently establish image authenticity.
- Dataset-source differences can introduce unintended classification bias.

A high confidence score does not guarantee that a prediction is correct.

RealTrace AI therefore presents its predictions and visualizations as supporting forensic information rather than definitive proof of authenticity.

---

## 🎓 Project Information

**Project Title:**

RealTrace AI: A Generalizable Forensic Intelligence Framework for Authenticity Verification of AI-Generated Visual Content

**Domain:**

Artificial Intelligence / Machine Learning / Computer Vision / Digital Forensics / Cybersecurity / Image Processing

**Project Type:**

B.Tech Computer Science Engineering (Cybersecurity) Final-Year Project

---

## 👥 Team Members

RealTrace AI was developed as a B.Tech Computer Science Engineering (Cybersecurity) Final-Year Project by:

| Team Member |
|---|
| **Durgjeet Kataria** |
| **Jay Kumar** |
| **Ankur Tetarwal** |
| **Gaurav Singh Solanki** |

---

## 🔮 Future Scope

Potential future improvements include:

- Training with additional modern image generators.
- Stronger cross-generator generalization.
- Advanced corruption-aware training.
- Compound image degradation evaluation.
- Improved confidence calibration.
- AI-generated region localization.
- C2PA Content Credentials and image provenance verification.
- Expanded forensic analysis.
- Video and deepfake detection.
- Larger real-world benchmark evaluation.

---

## 🌐 Deployment

RealTrace AI is deployed using **Streamlit Community Cloud**.

[🚀 **View Live Application**](https://realtrace-ai.streamlit.app/)

---

## 📜 Disclaimer

RealTrace AI is developed for academic, research, and digital-forensics experimentation.

Predictions generated by the system should not be treated as conclusive evidence regarding the authenticity or origin of an image.

Grad-CAM indicates regions that contributed to the model's prediction. FFT and DCT provide frequency-domain representations. None of these outputs individually constitute definitive forensic proof.

---

## ⭐ RealTrace AI

If you find this project useful, consider giving the repository a ⭐.

[🌐 **Explore RealTrace AI**](https://realtrace-ai.streamlit.app/)