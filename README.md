# Lightweight Video Violence Detection

## Overview

This repository contains the implementation of a deep learning model for real-life violence detection using a customized, lightweight version of the Vision Transformer (ViViT) architecture, designed for efficient video classification. The model focuses on achieving a balance between performance and computational cost, making it suitable for resource-constrained environments. It is trained on the [Real Life Violence Situations Dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-Dataset](https://www.kaggle.com/datasets/mohamedmustafareal-life-violence-situations-dataset/) hosted on Kaggle.

## Project Structure

- **`notebooks/`**: Jupyter notebooks for data exploration, visualization, 
and initial experimentation.
- **`src/`**: Source code for the project.
    - **`models/`**: Implementation of the Lightweight Video Vision Transformer model.
    - **`utils/`**:  Utility functions and helper scripts.
    - **`data_loader/`**: Data preprocessing and loading scripts.
- **`datasets/`**: Placeholder for the Real Life Violence Situations 
Dataset (not included in this repository).
- **`requirements.txt`**:  List of required Python packages.
- **`LICENSE.txt`**:  The MIT License (MIT).


## Getting Started

### Prerequisites

- Python 3.10.12+
- TensorFlow 2.20.0+
- Other dependencies specified in `requirements.txt`

### Installation

1. Clone the repository:

   ```bash
   git clone 
https://github.com/xeniarb/lightweight-video-violence-detection.git
   cd lightweight-video-violence-detection
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

### Usage

1. Download the Real Life Violence Situations Dataset from Kaggle and 
place it in the `datasets/` directory.

2.  **Training:**

    ```bash
    python3 src/train.py
    ```

3. **Evaluation:**

    ```bash
    python3 src/evaluate.py
    ```

## Model Performance

The Lightweight ViViT model achieved a mean accuracy of **61%** across 30 
epochs on the validation dataset. The model was trained using a Tesla T4 
GPU.  Here's a breakdown of the key metrics:

*   **Accuracy:** 61%
*   **Precision:** 0.65
*   **Recall:** 0.58
*   **F1-Score:** 0.61
*   **Loss (at epoch 30):** 0.72

**Performance Visualization:**

<img src="assets/accuracy.png" alt="Accuracy Curve"/>
<img src="assets/loss.png" alt="Loss Curve"/>

## Model Architecture & Hyperparameters

The Lightweight ViViT model is based on the Vision Transformer (ViT) 
architecture, adapted for video data. Key architectural components 
include:

*   **Input:**  Sequences of video frames.
*   **Patch Embedding:** Video frames are divided into patches and 
linearly embedded.
*   **Transformer Encoder:**  Multiple layers of transformer encoders 
process the embedded patches.
*   **Classification Head:** A final layer classifies the video based on 
the encoded features.

**Hyperparameters:**

*   **Number of Frames (Temporal Resolution):** 8
*   **Image Size:** 224x224
*   **Patch Size:** 16x16
*   **Embedding Size (Hidden Dimension):** 384
*   **Number of Attention Heads:** 6
*   **MLP Ratio:** 4 (controls the expansion factor in the feedforward 
network)
*   **Number of Encoder Blocks (Transformer Layers):** 8
*   **Batch Size:** 16
*   **Dropout Rate:** 0.1
*   **Number of Classes:** 2 (Violence / Non-Violence)
*   **Channels:** 3 (RGB)

## Next Steps & Potential Improvements

*   **Data Augmentation:** Implement more advanced data augmentation 
techniques (e.g., random crops, rotations, color jittering) to improve 
model generalization.
*   **Hyperparameter Tuning:** Explore a wider range of hyperparameter 
values using techniques like grid search or Bayesian optimization.
*   **Learning Rate Scheduling:** Implement a learning rate scheduler 
(e.g., cosine annealing, step decay) to optimize training.
*   **Model Scaling:** Investigate the impact of different model sizes 
(e.g., increasing the embedding size, number of layers) on performance.
*   **Transfer Learning:** Explore pre-training the model on a larger 
video dataset before fine-tuning on the violence detection dataset.

## Acknowledgments

*   [ViViT: A Video Vision Transformer](https://arxiv.org/abs/2103.15691)
*   [An Image is Worth 16x16 Words: Transformers for Image Recognition at 
Scale](https://arxiv.org/abs/2010.11929)
*   [How to Train Vision Transformer on Small-scale 
Datasets?](https://arxiv.org/abs/2210.07240)
*   [Training a Vision Transformer from scratch in less than 24 hours with 
1 GPU](https://arxiv.org/abs/2211.05187)
*   [Real Life Violence Detection](https://github.com/Abdulrahman-Adel/Real-Life-Violence-Detection)

## License

This project is licensed under the [MIT License](LICENSE).

## Contact

Xènia Riera Bonany<br>
Email: <xeniarb@gmail.com>
