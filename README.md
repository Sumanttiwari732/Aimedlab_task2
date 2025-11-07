# Prostate MRI Segmentation: Zero-Shot vs Fine-Tuned

## Overview
Compares pretrained MONAI prostate segmentation model performance before and after fine-tuning. Loads MRI scans, runs inference, calculates Dice scores, and generates visual comparisons showing improvements from fine-tuning.

## Features
- Zero-shot evaluation using pretrained MONAI model
- Fine-tuning with custom prostate MRI dataset
- Automated false positive removal via connected component analysis
- Dice score calculation for quantitative evaluation
- Side-by-side visual comparisons (axial and sagittal views)
- Comprehensive performance analysis with plots

## Requirements
```
monai
torch
numpy
pandas
matplotlib
scipy
pillow
SimpleITK
```

## Usage
1. Set `ZIP_PATH` to your data file location
2. Run: `python main.py`
3. Results saved to:
   - `comparison_visualizations/` - Patient comparison images
   - `comprehensive_analysis.png` - Overall performance summary
   - `models/` - Model checkpoints

## Output
- Zero-shot vs fine-tuned Dice scores
- Training loss curves
- Per-patient performance comparisons
- Visual segmentation overlays
