
# STEP 0: IMPORTS AND GLOBAL SETUP

import zipfile
import os
import pandas as pd
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from scipy.ndimage import label, binary_opening, binary_closing

import monai
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, ToTensord,
    Spacingd, Orientationd, NormalizeIntensityd, CropForegroundd,
    ResizeWithPadOrCropd
)
from monai.data import Dataset, DataLoader
from monai.metrics import DiceMetric
from monai.bundle import download, load
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from torch.optim import Adam

print(f"MONAI version: {monai.__version__}")



# STEP 1: CLASS DEFINITION AND INITIAL CONFIGURATION

class EnhancedZeroShotEvaluator:
    def __init__(self):
        print("=" * 60)
        print("STEP 1: CONFIGURATION")
        print("=" * 60)

        # Paths and names
        self.ZIP_PATH = "/Users/sumantratiwari/Desktop/Mhi/RA/task2/file_data.zip"
        self.EXTRACT_PATH = "data"
        self.BUNDLE_NAME = "prostate_mri_anatomy"
        self.BUNDLE_DIR = "./models"
        self.OUTPUT_DIR = "enhanced_predicted_masks"
        self.VISUAL_DIR = "comparison_visualizations"
        self.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        os.makedirs(self.VISUAL_DIR, exist_ok=True)
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)

        print(f"ZIP Path: {self.ZIP_PATH}")
        print(f"Extract Path: {self.EXTRACT_PATH}")
        print(f"Bundle Name: {self.BUNDLE_NAME}")
        print(f"Using device: {self.DEVICE}")

        # FIXED PREPROCESSING
        self.val_transforms = Compose([
            LoadImaged(keys=["image", "mask"]),
            EnsureChannelFirstd(keys=["image", "mask"]),
            CropForegroundd(keys=["image", "mask"], source_key="image", margin=10),
            Orientationd(keys=["image", "mask"], axcodes="RAS"),
            Spacingd(keys=["image", "mask"], pixdim=(0.5, 0.5, 0.5), mode=("bilinear", "nearest")),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            ResizeWithPadOrCropd(keys=["image", "mask"], spatial_size=(128, 128, 128)),
            ToTensord(keys=["image", "mask"])
        ])

        self.model = None

    def remove_false_positives(self, pred_binary):
        """Remove false positive predictions using connected component analysis"""
        pred_np = pred_binary.cpu().numpy()[0, 0]
        labeled, num_features = label(pred_np > 0)

        if num_features > 0:
            center = np.array(pred_np.shape) / 2
            component_scores = []
            for i in range(1, num_features + 1):
                component_mask = (labeled == i)
                component_size = np.sum(component_mask)
                if component_size < 100:
                    continue
                coords = np.where(component_mask)
                centroid = np.array([np.mean(coords[0]), np.mean(coords[1]), np.mean(coords[2])])
                distance = np.linalg.norm(centroid - center)
                max_distance = np.linalg.norm(center)
                centrality_score = 1 - (distance / max_distance)
                size_score = min(component_size / 10000, 1.0)
                score = 0.7 * centrality_score + 0.3 * size_score
                component_scores.append((i, score))

            if component_scores:
                best_component = max(component_scores, key=lambda x: x[1])[0]
                pred_cleaned = (labeled == best_component).astype(float)
                pred_cleaned = binary_closing(pred_cleaned, iterations=2)
                pred_cleaned = binary_opening(pred_cleaned, iterations=1)
                return torch.from_numpy(pred_cleaned[np.newaxis, np.newaxis, :, :, :]).float().to(pred_binary.device)

        return pred_binary

    # --- STEP 2: DATA EXTRACTION ---
    def step2_extract_and_prepare_data(self):
        print("\n" + "=" * 60)
        print("STEP 2: EXTRACT ZIP DATA AND PREPARE DATASET")
        print("=" * 60)

        if not os.path.exists(self.EXTRACT_PATH):
            print("Extracting ZIP file...")
            with zipfile.ZipFile(self.ZIP_PATH, 'r') as zip_ref:
                zip_ref.extractall(self.EXTRACT_PATH)
            print("ZIP extracted successfully")
        else:
            print("Data already extracted")

        file_data_path = os.path.join(self.EXTRACT_PATH, "file_data")
        patients = sorted([
            os.path.join(file_data_path, d) for d in os.listdir(file_data_path)
            if os.path.isdir(os.path.join(file_data_path, d))
        ])
        print(f"Found {len(patients)} patient folders")

        data_dicts = []
        skipped_patients = []

        for i, p in enumerate(patients):
            files = os.listdir(p)
            t2_files = [f for f in files if f.lower().endswith("_t2w.nii.gz")]
            gland_files = [f for f in files if f.lower().endswith("_gland.nii.gz")]

            if len(t2_files) == 0 or len(gland_files) == 0:
                skipped_patients.append(os.path.basename(p))
                continue

            data_dicts.append({
                "image": os.path.join(p, t2_files[0]),
                "mask": os.path.join(p, gland_files[0]),
                "patient_id": os.path.basename(p),
                "index": i
            })

        print(f"Prepared {len(data_dicts)} patient samples")
        if skipped_patients:
            print(f"WARNING: Skipped {len(skipped_patients)} patients: {skipped_patients}")

        return data_dicts

    # --- STEP 3: LOAD PRETRAINED MODEL ---
    def step3_load_pretrained_model(self):
        print("\n" + "=" * 60)
        print("STEP 3: LOAD PRETRAINED MONAI MODEL (ZERO-SHOT BASELINE)")
        print("=" * 60)

        model_path = os.path.join(self.BUNDLE_DIR, self.BUNDLE_NAME)
        if not os.path.exists(model_path):
            print("Downloading pretrained model...")
            download(name=self.BUNDLE_NAME, bundle_dir=self.BUNDLE_DIR)
        else:
            print("Model found locally.")

        print("Loading pretrained model...")
        self.model = load(name=self.BUNDLE_NAME, bundle_dir=model_path, device=self.DEVICE)
        self.model.eval()
        print("✅ Loaded pretrained MONAI prostate model (zero-shot baseline ready).")

    # --- STEP 4: FINE-TUNING ---
    def step4_fine_tune_model(self, data_dicts, epochs=10, lr=1e-5, batch_size=1):
        import torch.nn.functional as F

        print("\n" + "=" * 60)
        print(f"STEP 4: FINE-TUNING MODEL for {epochs} EPOCHS (LR: {lr})")
        print("=" * 60)

        if self.model is None:
            raise RuntimeError("Model must be loaded before fine-tuning.")

        train_ds = Dataset(data=data_dicts, transform=self.val_transforms)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        # Freeze encoder initially
        for name, param in self.model.named_parameters():
            if 'model.model.0' in name or 'model.model.1' in name:
                param.requires_grad = False

        optimizer = Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr)
        loss_fn = DiceLoss(to_onehot_y=False, sigmoid=False)

        best_loss = float('inf')
        self.model.train()
        epoch_losses = []

        for epoch in range(epochs):
            epoch_loss = 0.0

            # Unfreeze encoder after epoch 5
            if epoch == 5:
                for param in self.model.parameters():
                    param.requires_grad = True
                optimizer = Adam(self.model.parameters(), lr=lr / 2)
                print("Encoder layers unfrozen, learning rate halved.")

            for batch in train_loader:
                image = batch["image"].to(self.DEVICE)
                mask = batch["mask"].to(self.DEVICE)

                optimizer.zero_grad()
                pred = self.model(image)

                if isinstance(pred, dict):
                    pred = pred.get("pred", pred.get("output", list(pred.values())[0]))

                # Handle multi-channel output
                if pred.shape[1] == 3:
                    pred_gland = pred[:, 1:2] + pred[:, 2:3]
                elif pred.shape[1] == 2:
                    pred_gland = pred[:, 1:2]
                else:
                    pred_gland = pred

                pred_prob = torch.sigmoid(pred_gland)

                mask = mask.float()
                if mask.shape != pred_prob.shape:
                    mask = F.interpolate(mask, size=pred_prob.shape[2:], mode="nearest")

                loss = loss_fn(pred_prob, mask)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(train_loader)
            epoch_losses.append(avg_loss)

            # Save best model
            if avg_loss < best_loss:
                best_loss = avg_loss
                ckpt_path = os.path.join(self.BUNDLE_DIR, f"best_model_epoch{epoch + 1}.pth")
                torch.save(self.model.state_dict(), ckpt_path)

            print(f"Epoch [{epoch + 1}/{epochs}] | Avg Loss: {avg_loss:.5f}")

        self.model.eval()
        print(f" Fine-tuning completed. Best loss: {best_loss:.5f}")
        return epoch_losses

    # --- STEP 5: INFERENCE WITH PREDICTION STORAGE ---
    def step5_inference(self, data_dicts, label="Zero-Shot", store_predictions=False):
        """Run inference and optionally store predictions for visualization"""
        val_ds = Dataset(data=data_dicts, transform=self.val_transforms)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
        dice_metric = DiceMetric(include_background=False, reduction="mean")

        dice_scores = []
        patient_results = {}

        self.model.eval()
        with torch.no_grad():
            for batch in val_loader:
                image = batch["image"].to(self.DEVICE)
                mask = batch["mask"].to(self.DEVICE)
                patient_id = batch["patient_id"][0]

                # Inference
                pred = sliding_window_inference(image, (128, 128, 128), 1, self.model)
                if isinstance(pred, dict):
                    pred = pred.get("pred", pred.get("output", list(pred.values())[0]))

                # Process prediction
                if pred.shape[1] > 1:
                    pred_gland = torch.softmax(pred, dim=1)[:, 1:2]
                else:
                    pred_gland = torch.sigmoid(pred)

                pred_binary = (pred_gland > 0.5).float()
                pred_binary = self.remove_false_positives(pred_binary)
                mask_binary = (mask > 0.5).float()

                # Calculate Dice score
                dice_score = dice_metric(y_pred=pred_binary, y=mask_binary).mean().item()
                dice_scores.append(dice_score)

                # Store results
                patient_results[patient_id] = {
                    "dice_score": dice_score,
                }

                # Store predictions if requested
                if store_predictions:
                    patient_results[patient_id].update({
                        "image": image.cpu(),
                        "mask": mask.cpu(),
                        "prediction": pred_binary.cpu()
                    })

        mean_dice = np.nanmean(dice_scores)
        print(f"\n{label} Mean Dice Score: {mean_dice:.4f}")
        return dice_scores, mean_dice, patient_results

    # --- STEP 6: VISUAL COMPARISON ---
    def step6_visual_comparison(self, data_dicts, zs_results, ft_results, num_samples=5):
        """Create side-by-side visual comparisons of zero-shot vs fine-tuned predictions"""
        print("\n" + "=" * 60)
        print("STEP 6: GENERATING VISUAL COMPARISONS")
        print("=" * 60)

        # Select samples to visualize (evenly spaced + best/worst performers)
        all_patient_ids = [d["patient_id"] for d in data_dicts]

        # Get improvement scores
        improvements = {}
        for pid in all_patient_ids:
            if pid in zs_results and pid in ft_results:
                zs_dice = zs_results[pid]["dice_score"]
                ft_dice = ft_results[pid]["dice_score"]
                improvements[pid] = ft_dice - zs_dice

        # Select diverse samples
        sorted_by_improvement = sorted(improvements.items(), key=lambda x: x[1])

        selected_patients = []
        # Add worst performer
        selected_patients.append(sorted_by_improvement[0][0])
        # Add best performer
        selected_patients.append(sorted_by_improvement[-1][0])
        # Add median performers
        n_middle = min(num_samples - 2, len(sorted_by_improvement) - 2)
        step = max(1, len(sorted_by_improvement) // (n_middle + 1))
        for i in range(1, n_middle + 1):
            idx = min(i * step, len(sorted_by_improvement) - 1)
            selected_patients.append(sorted_by_improvement[idx][0])

        selected_patients = selected_patients[:num_samples]

        print(f"Visualizing {len(selected_patients)} patients:")

        for patient_id in selected_patients:
            if patient_id not in zs_results or patient_id not in ft_results:
                continue

            # Get stored data
            zs_data = zs_results[patient_id]
            ft_data = ft_results[patient_id]

            image = zs_data["image"][0, 0].numpy()
            mask = zs_data["mask"][0, 0].numpy()
            pred_zs = zs_data["prediction"][0, 0].numpy()
            pred_ft = ft_data["prediction"][0, 0].numpy()

            zs_dice = zs_data["dice_score"]
            ft_dice = ft_data["dice_score"]
            improvement = ft_dice - zs_dice

            # Get middle slice
            mid_slice = image.shape[2] // 2

            # Create visualization
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))

            # Row 1: Axial view
            axes[0, 0].imshow(image[:, :, mid_slice], cmap='gray')
            axes[0, 0].set_title('Original MRI\n(Axial)', fontsize=12, fontweight='bold')
            axes[0, 0].axis('off')

            axes[0, 1].imshow(image[:, :, mid_slice], cmap='gray')
            axes[0, 1].imshow(mask[:, :, mid_slice], cmap='Reds', alpha=0.5)
            axes[0, 1].contour(pred_zs[:, :, mid_slice], colors='blue', linewidths=2)
            axes[0, 1].set_title(f'Zero-Shot\nDice: {zs_dice:.4f}', fontsize=12, fontweight='bold')
            axes[0, 1].axis('off')

            axes[0, 2].imshow(image[:, :, mid_slice], cmap='gray')
            axes[0, 2].imshow(mask[:, :, mid_slice], cmap='Reds', alpha=0.5)
            axes[0, 2].contour(pred_ft[:, :, mid_slice], colors='green', linewidths=2)
            axes[0, 2].set_title(f'Fine-Tuned\nDice: {ft_dice:.4f}', fontsize=12, fontweight='bold')
            axes[0, 2].axis('off')

            # Row 2: Sagittal view
            mid_sagittal = image.shape[0] // 2

            axes[1, 0].imshow(image[mid_sagittal, :, :].T, cmap='gray', origin='lower')
            axes[1, 0].set_title('Original MRI\n(Sagittal)', fontsize=12, fontweight='bold')
            axes[1, 0].axis('off')

            axes[1, 1].imshow(image[mid_sagittal, :, :].T, cmap='gray', origin='lower')
            axes[1, 1].imshow(mask[mid_sagittal, :, :].T, cmap='Reds', alpha=0.5, origin='lower')
            axes[1, 1].contour(pred_zs[mid_sagittal, :, :].T, colors='blue', linewidths=2)
            axes[1, 1].set_title('Zero-Shot (Sagittal)', fontsize=12, fontweight='bold')
            axes[1, 1].axis('off')

            axes[1, 2].imshow(image[mid_sagittal, :, :].T, cmap='gray', origin='lower')
            axes[1, 2].imshow(mask[mid_sagittal, :, :].T, cmap='Reds', alpha=0.5, origin='lower')
            axes[1, 2].contour(pred_ft[mid_sagittal, :, :].T, colors='green', linewidths=2)
            axes[1, 2].set_title('Fine-Tuned (Sagittal)', fontsize=12, fontweight='bold')
            axes[1, 2].axis('off')

            # Add overall title with improvement
            improvement_text = f"↑ +{improvement:.4f}" if improvement > 0 else f"↓ {improvement:.4f}"
            color = 'green' if improvement > 0 else 'red'
            fig.suptitle(f'Patient: {patient_id} | Improvement: {improvement_text}',
                         fontsize=16, fontweight='bold', color=color)

            plt.tight_layout()

            # Save figure
            output_file = os.path.join(self.VISUAL_DIR, f'{patient_id}_comparison.png')
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"  ✓ {patient_id}: ZS={zs_dice:.4f} → FT={ft_dice:.4f} (Δ={improvement:+.4f})")

        print(f"\n Visual comparisons saved to: {self.VISUAL_DIR}/")

    # --- STEP 7: SUMMARY STATISTICS ---
    def step7_create_summary(self, zs_scores, ft_scores, zs_mean, ft_mean, epoch_losses):
        """Create comprehensive summary plots and statistics"""
        print("\n" + "=" * 60)
        print("STEP 7: GENERATING SUMMARY STATISTICS")
        print("=" * 60)

        # Create figure with multiple subplots
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

        # 1. Training Loss Curve
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(range(1, len(epoch_losses) + 1), epoch_losses, marker='o',
                 linewidth=2, markersize=6, color='red', label='Training Loss')
        ax1.set_xlabel('Epoch', fontsize=11)
        ax1.set_ylabel('Loss', fontsize=11)
        ax1.set_title('Training Loss Progression', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # 2. Dice Score Comparison
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.bar(['Zero-Shot', 'Fine-Tuned'], [zs_mean, ft_mean],
                color=['#3498db', '#2ecc71'], alpha=0.7, edgecolor='black', linewidth=2)
        ax2.set_ylabel('Mean Dice Score', fontsize=11)
        ax2.set_title('Overall Performance Comparison', fontsize=12, fontweight='bold')
        ax2.set_ylim([0, 1])
        ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Baseline')
        ax2.legend()
        for i, v in enumerate([zs_mean, ft_mean]):
            ax2.text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')

        # 3. Improvement Distribution
        ax3 = fig.add_subplot(gs[0, 2])
        improvements = np.array(ft_scores) - np.array(zs_scores)
        ax3.hist(improvements, bins=20, color='purple', alpha=0.7, edgecolor='black')
        ax3.axvline(x=0, color='red', linestyle='--', linewidth=2, label='No Change')
        ax3.set_xlabel('Dice Improvement', fontsize=11)
        ax3.set_ylabel('Frequency', fontsize=11)
        ax3.set_title('Distribution of Improvements', fontsize=12, fontweight='bold')
        ax3.legend()

        # 4. Per-Patient Comparison
        ax4 = fig.add_subplot(gs[1, :])
        patient_indices = range(len(zs_scores))
        ax4.plot(patient_indices, zs_scores, 'o-', label='Zero-Shot',
                 color='blue', alpha=0.6, linewidth=1.5, markersize=4)
        ax4.plot(patient_indices, ft_scores, 's-', label='Fine-Tuned',
                 color='green', alpha=0.6, linewidth=1.5, markersize=4)
        ax4.axhline(y=zs_mean, color='blue', linestyle='--', alpha=0.5, linewidth=2)
        ax4.axhline(y=ft_mean, color='green', linestyle='--', alpha=0.5, linewidth=2)
        ax4.set_xlabel('Patient Index', fontsize=11)
        ax4.set_ylabel('Dice Score', fontsize=11)
        ax4.set_title('Per-Patient Performance Comparison', fontsize=12, fontweight='bold')
        ax4.legend(loc='lower right')
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim([0, 1])

        # Overall title
        improvement_pct = ((ft_mean - zs_mean) / zs_mean) * 100
        fig.suptitle(f'Fine-Tuning Analysis: {improvement_pct:+.1f}% Improvement',
                     fontsize=16, fontweight='bold')

        # Save figure
        output_path = "comprehensive_analysis.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f" Comprehensive analysis saved to: {output_path}")

        # Print statistics
        print("\n Detailed Statistics:")
        print(f"  Zero-Shot Performance:")
        print(f"    • Mean:   {zs_mean:.4f}")
        print(f"    • Std:    {np.std(zs_scores):.4f}")
        print(f"    • Min:    {np.min(zs_scores):.4f}")
        print(f"    • Max:    {np.max(zs_scores):.4f}")
        print(f"  Fine-Tuned Performance:")
        print(f"    • Mean:   {ft_mean:.4f}")
        print(f"    • Std:    {np.std(ft_scores):.4f}")
        print(f"    • Min:    {np.min(ft_scores):.4f}")
        print(f"    • Max:    {np.max(ft_scores):.4f}")
        print(f"  Improvement:")
        print(f"    • Mean:   {ft_mean - zs_mean:+.4f}")
        print(f"    • Percent: {improvement_pct:+.1f}%")
        print(f"    • Patients Improved: {np.sum(improvements > 0)}/{len(improvements)}")



# MAIN EXECUTION

def main():
    evaluator = EnhancedZeroShotEvaluator()

    # Step 2: Extract and prepare data
    data_dicts = evaluator.step2_extract_and_prepare_data()
    if not data_dicts:
        print(" No data found.")
        return

    # Step 3: Load pretrained model
    evaluator.step3_load_pretrained_model()

    # Step 5a: Zero-shot evaluation (with prediction storage)
    print("\n" + "=" * 60)
    print("EVALUATING ZERO-SHOT PERFORMANCE")
    print("=" * 60)
    zs_dice_scores, zs_mean_dice, zs_results = evaluator.step5_inference(
        data_dicts, label="Zero-Shot", store_predictions=True
    )

    # Step 4: Fine-tuning
    epoch_losses = evaluator.step4_fine_tune_model(data_dicts, epochs=10, lr=1e-5)

    # Step 5b: Fine-tuned evaluation (with prediction storage)
    print("\n" + "=" * 60)
    print("EVALUATING FINE-TUNED PERFORMANCE")
    print("=" * 60)
    ft_dice_scores, ft_mean_dice, ft_results = evaluator.step5_inference(
        data_dicts, label="Fine-Tuned", store_predictions=True
    )

    # Step 6: Generate visual comparisons
    evaluator.step6_visual_comparison(data_dicts, zs_results, ft_results, num_samples=5)

    # Step 7: Create comprehensive summary
    evaluator.step7_create_summary(zs_dice_scores, ft_dice_scores,
                                   zs_mean_dice, ft_mean_dice, epoch_losses)

    # Final summary
    print("\n" + "=" * 60)
    print(" PROGRAM COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f" Results Summary:")
    print(f"  • Zero-Shot Mean Dice:    {zs_mean_dice:.4f}")
    print(f"  • Fine-Tuned Mean Dice:   {ft_mean_dice:.4f}")
    print(f"  • Absolute Improvement:   {(ft_mean_dice - zs_mean_dice):.4f}")
    print(f"  • Relative Improvement:   +{((ft_mean_dice - zs_mean_dice) / zs_mean_dice) * 100:.1f}%")
    print(f"\n Outputs Generated:")
    print(f"  • Visual comparisons:      {evaluator.VISUAL_DIR}/")
    print(f"  • Comprehensive analysis:  comprehensive_analysis.png")
    print(f"  • Model checkpoints:       {evaluator.BUNDLE_DIR}/")
    print(f"  • Predicted masks:         {evaluator.OUTPUT_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()