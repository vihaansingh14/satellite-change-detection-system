# 🛰️ Satellite Change Detection System (xView2)

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end deep learning pipeline for automated satellite imagery damage assessment based on the xView2/xBD dataset. This system utilizes a dual-stage architecture to first localize building footprints and then classify the level of damage by comparing pre- and post-disaster imagery.

---

## 🏗️ Pipeline Architecture

The system operates in a two-stage sequential workflow:

```mermaid
graph TD
    A[Pre-Disaster Image] --> B[Stage 1: Building Localization]
    B --> C[ResNet34-UNet]
    C --> D[Building Probability Mask]
    
    A --> E[Stage 2: Damage Classification]
    F[Post-Disaster Image] --> E
    D --> E
    E --> G[Siamese ResNet34-UNet]
    G --> H[Classified Damage Map]
    
    subgraph "Damage Levels"
    H1[No Damage]
    H2[Minor Damage]
    H3[Major Damage]
    H4[Destroyed]
    end
```

### Stage 1: Building Localization
Uses a **ResNet34-backbone UNet** to extract building footprints from pre-disaster imagery. This stage isolates the "where" of the analysis.

### Stage 2: Damage Classification
Features a **Siamese Architecture** with shared weights. It simultaneously processes pre- and post-disaster imagery, using "difference-skip-connections" to highlight structural changes and classify damage into five categories (No Damage, Minor, Major, Destroyed, and Background).

---

## ✨ Key Features
- **Sliding Window Inference**: Handles high-resolution (1024x1024+) satellite tiles efficiently.
- **Data Augmentation**: Robust training using `albumentations` for varying satellite angles and lighting.
- **Orchestration**: Single entry point via `main.py` for preprocessing, training, and inference.
- **ONNX Export**: Ready-to-deploy models optimized for production environments.
- **Monitoring**: Full integration with **Weights & Biases** for experiment tracking.

---

## 🚀 Getting Started

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/your-username/satellite-change-detection-system.git
cd satellite-change-detection-system

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation
Place the xView2 dataset in the `data/` directory:
```text
data/
└── archive/
    ├── train/
    │   └── train/ (images & labels)
    └── test/
        └── test/ (images & labels)
```

### 3. Running the Pipeline
The system uses a master orchestrator (`main.py`) to manage all stages:

| Task | Command |
| :--- | :--- |
| **Setup** | `python main.py setup` |
| **Preprocess** | `python main.py preprocess` |
| **Train Localization** | `python main.py train --stage 1` |
| **Train Damage** | `python main.py train --stage 2` |
| **Inference** | `python main.py infer` |
| **Audit/Metrics** | `python main.py audit` |
| **Export ONNX** | `python main.py export` |

---

## 📊 Evaluation Metrics
The system is evaluated using the xView2 Competition F1-Score:
- **Localizer**: IoU (Intersection over Union).
- **Damage Classifier**: Weighted F1-Score across all damage classes.

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing
Contributions are what make the open-source community such an amazing place to learn, inspire, and create. Please see [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## 🎓 Citation
If you use this project in your research, please cite it using the [CITATION.cff](CITATION.cff) file.
