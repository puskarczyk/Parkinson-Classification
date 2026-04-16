# Overview

This project implements a sophisticated speech processing pipeline designed for Parkinson's Disease detection from voice recordings. It utilizes Self-Supervised Learning (SSL) to learn robust speech representations from massive unlabeled datasets (Common Voice) before fine-tuning on specific medical diagnostic tasks.

The system is capable of processing both raw 1D audio signals (waveforms) and 2D time-frequency representations (Mel-spectrograms).

## Key Features
- Self-Supervised Pre-training: Implements a masking strategy where the model reconstructs missing audio parts, forcing it to learn high-level contextual features.
- Multi-Modal Architecture: Supports 1D CNNs for raw waveforms and 2D Encoders for Mel-spectrograms.
- Medical Diagnostics: Specialized evaluation module for voice pathologies with built-in statistical analysis (ROC, Confusion Matrix).
- Advanced Data Pipeline: Automated MP3 to WAV conversion, resampling (16kHz), and dynamic masking logic.

## High-Performance Computing (HPC)

The training process was scaled using the PLGrid Infrastructure on high-end hardware:
- Hardware: Accelerated on NVIDIA GH200 Grace Hopper Superchips.
- Orchestration: Managed via SLURM scripts for efficient resource allocation and job scheduling.
- Optimization: Custom environment management and I/O optimization to handle large-scale audio processing (Common Voice 22.0).

## Project Structure

- dataloader.py: The data engine. Handles normalization, feature extraction, and masking logic.
- CommonVoiceTraining_4.py: Large-scale pre-training script with checkpointing and loss visualization.
- PD_network_3.py: Downstream classification module for medical fine-tuning and diagnostic reporting.
- train_job.sh: SLURM configuration script for HPC deployment.

## Performance & Evaluation

The project provides deep insights through:
- ROC-AUC Curves: Measuring diagnostic sensitivity and specificity.
- Confusion Matrices: Visualizing detection accuracy for pathological vs. control groups.
- Confidence Histograms: Analyzing model certainty in its classifications.