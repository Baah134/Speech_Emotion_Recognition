# Audit of State-of-the-Art Speech Emotion Recognition (SER) Architectures

## Overview
This repository contains the codebase for replicating and auditing several State-of-the-Art (SOTA) Speech Emotion Recognition (SER) models. 

The primary objective of this project is not just to reproduce published results, but to rigorously test a pervasive claim in modern audio machine learning: **Do these highly accurate models actually learn the universal acoustic signatures of human emotion, or are they simply memorizing the voices of the speakers in the training data?**

By enforcing strict, speaker-independent evaluation protocols, this repository documents how leading deep learning architectures fundamentally struggle to generalize to unseen speakers in real-world scenarios.

## Motivation: The "98% Accuracy" Illusion
The machine learning community has seen a surge of SER papers claiming >95% accuracy using transformer-based architectures and Self-Supervised Learning (SSL) embeddings like Wav2Vec 2.0. However, many of these models evaluate their performance using random train/test splits. 

In a random split, audio clips from the *same speaker* end up in both the training and testing sets. As a result, the model inadvertently learns physical speaker identity (vocal cord texture, pitch baseline, gender) rather than the underlying emotional state. When deployed in the wild against a stranger, the model's accuracy frequently collapses. This research seeks to empirically prove and quantify this generalization gap.

## Real-World Applications
Solving the speaker-generalization problem is the critical bottleneck preventing SER from being deployed in high-stakes environments:
* **Healthcare & Ambient Intelligence:** Continuous, passive monitoring of patient mental health and cognitive decline (e.g., detecting depression or high anxiety).
* **Call Centers & Customer Support:** Real-time sentiment analysis for routing frustrated callers to human escalation teams.
* **Human-Computer Interaction (HCI):** Enabling embodied AI, robotics, and virtual assistants to respond with empathetic, context-aware actions based on the user's emotional state.

## Architectures Replicated
The `replications/` directory contains rebuilt models inspired by recent SOTA paradigms in the SER domain. The replicated architectures focus on:

1. **Self-Supervised Learning (SSL) Transformers:** Fine-tuning base representations from models like Facebook's Wav2Vec 2.0, utilizing 13-layer weighted averaging and downstream transformer blocks.
2. **Acoustic & Physical Feature Extractors:** Architectures relying on high-resolution Mel-spectrograms processed through ResNet-style Convolutional Neural Networks (CNNs).
3. **Multi-Modal Late Fusion:** Systems that independently process Mel-spectrograms (for texture) and extracted Prosodic statistics (pitch, energy, zero-crossing rate), concatenating them into a shared classification head.
4. **Attention-Pooling Mechanisms:** Implementations of spatial and temporal attention (similar to EmoFormer) to identify the specific frames in a 5-second audio clip where the emotional peak occurs.

## The Core Finding: Generalization Failure
To test robustness, all models in this repository were evaluated using a strict **Speaker-Independent Protocol** across multiple benchmark datasets. The data was explicitly partitioned to ensure that the speakers in the testing sets were completely unseen by the network during training and validation.

### Results
When replicated, the architectures successfully achieved near-perfect accuracy on the training data and high validation accuracy. However, upon encountering the unseen test speakers across the evaluated datasets, the models exhibited catastrophic performance drops. 

**Key Insights:**
* The models heavily overfit to the acoustic environments and vocal tract shapes of the training speakers.
* "Sadness" and "Neutral" states are frequently confused, as models rely on physical volume rather than nuanced pitch variance.
* Current SOTA architectures require aggressive data augmentation (pitch shifting, time-stretching, noise injection) to prevent speaker memorization, a step frequently omitted in baseline literature.

## Repository Structure

```text
├── replications/
│   ├── baseline_model_1.ipynb       # Standalone Jupyter Notebook
│   ├── baseline_model_2.ipynb       # Standalone Jupyter Notebook
│   └── ...
└── README.md
```

## Conclusion
This repository serves as an empirical audit for the speech processing community. It highlights that building complex, multi-headed transformers is not a substitute for rigorous, out-of-distribution evaluation. Future research in SER must prioritize generalization over chasing benchmark high scores on randomized splits.
