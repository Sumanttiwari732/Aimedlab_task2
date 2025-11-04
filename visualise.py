import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, ToTensord
from monai.transforms import Spacingd, Orientationd, NormalizeIntensityd, CropForegroundd, ResizeWithPadOrCropd
from monai.data import Dataset
from monai.bundle import load
from monai.inferers import sliding_window_inference
from scipy.ndimage import binary_closing, binary_opening, label


class CleanAxialVisualizer:
    def __init__(self, model_checkpoint_path, data_path="data/file_data"):
        """Initialize the visualizer with a fine-tuned model checkpoint"""
        self.data_path = data_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load model
        print(f"Loading model from: {model_checkpoint_path}")
        bundle_dir = "./models/prostate_mri_anatomy"
        self.model = load(name="prostate_mri_anatomy", bundle_dir=bundle_dir, device=self.device)
        self.model.load_state_dict(torch.load(model_checkpoint_path, map_location=self.device))
        self.model.eval()
        print("✅ Model loaded successfully")

        # Transforms
        self.transforms = Compose([
            LoadImaged(keys=["image", "mask"]),
            EnsureChannelFirstd(keys=["image", "mask"]),
            CropForegroundd(keys=["image", "mask"], source_key="image", margin=10),
            Orientationd(keys=["image", "mask"], axcodes="RAS"),
            Spacingd(keys=["image", "mask"], pixdim=(0.5, 0.5, 0.5), mode=("bilinear", "nearest")),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            ResizeWithPadOrCropd(keys=["image", "mask"], spatial_size=(128, 128, 128)),
            ToTensord(keys=["image", "mask"])
        ])

        # Prepare dataset
        self.data_dicts = self._prepare_dataset()

    def _prepare_dataset(self):
        """Prepare dataset from file structure"""
        patients = sorted([
            os.path.join(self.data_path, d) for d in os.listdir(self.data_path)
            if os.path.isdir(os.path.join(self.data_path, d))
        ])

        data_dicts = []
        for p in patients:
            files = os.listdir(p)
            t2_files = [f for f in files if f.lower().endswith("_t2w.nii.gz")]
            gland_files = [f for f in files if f.lower().endswith("_gland.nii.gz")]

            if len(t2_files) > 0 and len(gland_files) > 0:
                data_dicts.append({
                    "image": os.path.join(p, t2_files[0]),
                    "mask": os.path.join(p, gland_files[0]),
                    "patient_id": os.path.basename(p)
                })

        print(f"Found {len(data_dicts)} patients")
        return data_dicts

    def remove_false_positives(self, pred_binary):
        """Remove false positive predictions"""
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

    def predict(self, patient_index):
        """Run prediction on a specific patient"""
        data_dict = self.data_dicts[patient_index]

        # Transform data
        dataset = Dataset(data=[data_dict], transform=self.transforms)
        batch = dataset[0]

        image = batch["image"].unsqueeze(0).to(self.device)
        mask = batch["mask"].unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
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

        # Calculate Dice score
        mask_binary = (mask > 0.5).float()
        intersection = (pred_binary * mask_binary).sum()
        dice = (2.0 * intersection) / (pred_binary.sum() + mask_binary.sum() + 1e-8)

        return {
            "image": image[0, 0].cpu().numpy(),
            "mask": mask[0, 0].cpu().numpy(),
            "prediction": pred_binary[0, 0].cpu().numpy(),
            "dice": dice.item(),
            "patient_id": data_dict["patient_id"]
        }

    def visualize_patient_axial(self, patient_index):
        """Create clean axial view visualization for a single patient"""
        from scipy.ndimage import gaussian_filter

        result = self.predict(patient_index)

        image = result["image"]
        mask = result["mask"]
        pred = result["prediction"]
        dice = result["dice"]
        patient_id = result["patient_id"]

        # Create figure with only axial view
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Get middle slice
        mid_axial = image.shape[2] // 2
        img_slice = image[:, :, mid_axial]
        mask_slice = mask[:, :, mid_axial]
        pred_slice = pred[:, :, mid_axial]

        # 1. Original MRI
        axes[0].imshow(img_slice, cmap='gray', vmin=0, vmax=1)
        axes[0].set_title('Original MRI', fontsize=14, fontweight='bold')
        axes[0].axis('off')

        # 2. Ground Truth Overlay with blurred background
        if mask_slice.max() > 0:
            # Create blurred background
            blurred_bg = gaussian_filter(img_slice, sigma=2.0)
            # Blend original and blurred based on mask
            mask_binary = (mask_slice > 0.5).astype(float)
            # Dilate mask slightly for smooth transition
            from scipy.ndimage import binary_dilation
            mask_dilated = binary_dilation(mask_binary, iterations=3).astype(float)
            mask_dilated = gaussian_filter(mask_dilated, sigma=2.0)

            blended = img_slice * mask_dilated + blurred_bg * (1 - mask_dilated)
            axes[1].imshow(blended, cmap='gray', vmin=0, vmax=1)

            # Add subtle overlay
            masked_gt = np.ma.masked_where(mask_slice < 0.5, mask_slice)
            axes[1].imshow(masked_gt, cmap='Reds', alpha=0.3, vmin=0, vmax=1)
        else:
            axes[1].imshow(img_slice, cmap='gray', vmin=0, vmax=1)
        axes[1].set_title('Ground Truth', fontsize=14, fontweight='bold')
        axes[1].axis('off')

        # 3. Prediction Overlay with blurred background
        if pred_slice.max() > 0:
            # Create blurred background
            blurred_bg = gaussian_filter(img_slice, sigma=2.0)
            # Use prediction mask for blending
            pred_binary = (pred_slice > 0.5).astype(float)
            from scipy.ndimage import binary_dilation
            pred_dilated = binary_dilation(pred_binary, iterations=3).astype(float)
            pred_dilated = gaussian_filter(pred_dilated, sigma=2.0)

            blended = img_slice * pred_dilated + blurred_bg * (1 - pred_dilated)
            axes[2].imshow(blended, cmap='gray', vmin=0, vmax=1)

            # Add contours
            if mask_slice.max() > 0:
                axes[2].contour(mask_slice, levels=[0.5], colors='#FF4444',
                                linewidths=2, linestyles='--', alpha=0.9)
            # Add subtle prediction overlay
            masked_pred = np.ma.masked_where(pred_slice < 0.5, pred_slice)
            axes[2].imshow(masked_pred, cmap='Greens', alpha=0.25, vmin=0, vmax=1)
        else:
            axes[2].imshow(img_slice, cmap='gray', vmin=0, vmax=1)
            if mask_slice.max() > 0:
                axes[2].contour(mask_slice, levels=[0.5], colors='#FF4444',
                                linewidths=2, linestyles='--', alpha=0.9)
        axes[2].set_title('Prediction', fontsize=14, fontweight='bold')
        axes[2].axis('off')

        # Overall title
        fig.suptitle(f'Patient: {patient_id} | Dice Score: {dice:.4f}',
                     fontsize=16, fontweight='bold', y=0.98)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        return fig

    def visualize_multiple(self, num_patients=5, save_dir="axial_visualizations"):
        """Visualize multiple patients (axial view only) and save results"""
        os.makedirs(save_dir, exist_ok=True)

        # Select evenly spaced patients
        indices = np.linspace(0, len(self.data_dicts) - 1, num_patients, dtype=int)

        results = []
        for idx in indices:
            print(f"Visualizing patient {idx + 1}/{len(self.data_dicts)}...")
            fig = self.visualize_patient_axial(idx)

            patient_id = self.data_dicts[idx]["patient_id"]
            result = self.predict(idx)

            output_path = os.path.join(save_dir, f"{patient_id}_axial.png")
            fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close(fig)

            results.append({
                "patient_id": patient_id,
                "dice": result["dice"],
                "path": output_path
            })

            print(f"  ✓ Dice: {result['dice']:.4f} | Saved: {output_path}")

        print(f"\n✅ All visualizations saved to: {save_dir}/")

        # Print summary
        print("\n📊 Summary:")
        for r in results:
            print(f"  {r['patient_id']}: Dice = {r['dice']:.4f}")


def main():
    """Main function to run clean axial visualizations"""
    # UPDATE THIS to match your actual checkpoint file name
    MODEL_PATH = "./models/best_model_epoch10.pth"

    print("=" * 60)
    print("CLEAN AXIAL VIEW VISUALIZER")
    print("=" * 60)

    # Initialize visualizer
    viz = CleanAxialVisualizer(
        model_checkpoint_path=MODEL_PATH,
        data_path="data/file_data"
    )

    print(f"\nTotal patients available: {len(viz.data_dicts)}")

    # Visualize multiple patients (axial view only)
    print("\nGenerating clean axial visualizations...")
    viz.visualize_multiple(num_patients=5, save_dir="axial_visualizations")

    print("\n" + "=" * 60)
    print("✅ VISUALIZATION COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()