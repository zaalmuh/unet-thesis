"""
Evaluation metrics for breast ultrasound lesion segmentation.

Primary metrics used in the thesis:
  - JSI  (Jaccard Similarity Index) = MeanIoU for the positive class
  - DSC  (Dice Similarity Coefficient) = 2·JSI / (1 + JSI)
  - Binary pixel accuracy

Helper functions return pandas DataFrames for easy aggregation and export.
"""

import numpy as np
import pandas as pd
from tensorflow.keras.metrics import MeanIoU


# ---------------------------------------------------------------------------
# Per-image metrics
# ---------------------------------------------------------------------------

def compute_iou(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> float:
    """Compute Jaccard Similarity Index (IoU) between prediction and ground truth.

    Args:
        pred     : Predicted probability map, shape (H, W) or (H, W, 1).
        gt       : Ground truth mask, same shape.
        threshold: Binarisation threshold (default 0.5).

    Returns:
        IoU score in [0, 1].
    """
    pred_bin = pred.squeeze() > threshold
    gt_bin   = gt.squeeze() > threshold
    intersection = np.logical_and(pred_bin, gt_bin).sum()
    union        = np.logical_or(pred_bin, gt_bin).sum()
    return float(intersection) / float(union) if union > 0 else 1.0


def compute_dice(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> float:
    """Compute Dice Similarity Coefficient.

    Equivalent to 2·IoU / (1 + IoU) when computed from a confusion matrix.
    """
    pred_bin = (pred.squeeze() > threshold).astype(bool)
    gt_bin   = (gt.squeeze() > threshold).astype(bool)
    im_sum = pred_bin.sum() + gt_bin.sum()
    if im_sum == 0:
        return 1.0
    return 2.0 * np.logical_and(pred_bin, gt_bin).sum() / im_sum


# ---------------------------------------------------------------------------
# Batch evaluation → DataFrame
# ---------------------------------------------------------------------------

def evaluate_model_to_dataframe(
    model,
    X: np.ndarray,
    y: np.ndarray,
    prefix: str = '',
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Evaluate a segmentation model on a dataset and return per-image metrics.

    Uses Keras MeanIoU (num_classes=2) which equals the standard JSI formula:
        JSI = TP / (TP + FP + FN)
    DSC is derived as:
        DSC = 2·JSI / (1 + JSI)

    Args:
        model    : Trained Keras model.
        X        : Input images, shape (N, H, W, C).
        y        : Ground truth masks, shape (N, H, W, 1).
        prefix   : Column name prefix, e.g. 'unet' → columns 'JSI_unet', 'DSC_unet'.
        threshold: Binarisation threshold.

    Returns:
        DataFrame with columns: case, JSI_{prefix}, DSC_{prefix}
    """
    cases, jsi_vals, dsc_vals = [], [], []

    for i in range(X.shape[0]):
        y_pred = model.predict(np.expand_dims(X[i], 0), verbose=0)[0]
        y_pred_bin = y_pred > threshold

        iou_metric = MeanIoU(num_classes=2)
        iou_metric.update_state(y_pred_bin, y[i])
        jsi = float(iou_metric.result().numpy())
        dsc = (2 * jsi) / (1 + jsi) if (1 + jsi) > 0 else 0.0

        cases.append(f'case-{i}')
        jsi_vals.append(jsi)
        dsc_vals.append(dsc)

    col_jsi = f'JSI_{prefix}' if prefix else 'JSI'
    col_dsc = f'DSC_{prefix}' if prefix else 'DSC'

    return pd.DataFrame({'case': cases, col_jsi: jsi_vals, col_dsc: dsc_vals})


def evaluate_model(model, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict:
    """Return aggregate metrics (mean ± std) for quick inspection.

    Returns:
        dict with keys: JSI_mean, JSI_std, DSC_mean, DSC_std
    """
    df = evaluate_model_to_dataframe(model, X, y, threshold=threshold)
    jsi_col = [c for c in df.columns if 'JSI' in c][0]
    dsc_col = [c for c in df.columns if 'DSC' in c][0]
    return {
        'JSI_mean': df[jsi_col].mean(),
        'JSI_std':  df[jsi_col].std(),
        'DSC_mean': df[dsc_col].mean(),
        'DSC_std':  df[dsc_col].std(),
    }


# ---------------------------------------------------------------------------
# Feature extraction for correlation analysis
# ---------------------------------------------------------------------------

def extract_lesion_features(X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Extract morphological and texture features from ground-truth masks.

    Features computed:
      Morphological  : lesion_area, circularity, solidity, elongation, extent, eccentricity
      Intensity      : contrast (lesion/background ratio), cnr, edge_sharpness
      Texture (GLCM) : contrast, energy, correlation, homogeneity, ASM, dissimilarity

    Requires scikit-image and OpenCV.

    Args:
        X : Images, shape (N, H, W, 1), float in [0, 1].
        y : Ground truth masks, shape (N, H, W, 1), float in [0, 1].

    Returns:
        DataFrame with one row per image.
    """
    import cv2
    from skimage import morphology, measure
    from skimage.feature import graycomatrix, graycoprops
    from skimage.util import img_as_ubyte

    records = []

    for i in range(y.shape[0]):
        mask_bin = y[i, :, :, 0] > 0.5
        labeled  = morphology.label(mask_bin)
        regions  = measure.regionprops(labeled)

        image_u8 = img_as_ubyte(X[i, :, :, 0])
        mask_u8  = (mask_bin * 255).astype(np.uint8)

        # --- GLCM texture on the masked ROI ---
        masked_img = cv2.bitwise_and(image_u8, image_u8, mask=mask_u8)
        rx, ry, rw, rh = cv2.boundingRect(mask_u8)
        roi = masked_img[ry:ry + rh, rx:rx + rw]
        glcm = graycomatrix(roi, distances=[1],
                            angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                            levels=256, symmetric=True, normed=True)

        # --- Intensity features ---
        les_mean  = np.mean(X[i, :, :, 0][mask_bin])
        les_std   = np.std(X[i, :, :, 0][mask_bin])
        bg_mean   = np.mean(X[i, :, :, 0][~mask_bin])
        bg_std    = np.std(X[i, :, :, 0][~mask_bin])
        contrast  = les_mean / bg_mean if bg_mean > 0 else 0.0
        cnr       = abs(les_mean - bg_mean) / np.sqrt(les_std**2 + bg_std**2 + 1e-9)
        lap       = cv2.Laplacian(X[i, :, :, 0], cv2.CV_64F)
        edge_sharpness = np.var(lap * mask_bin)

        row = {
            'lesion_area':    sum(r.area for r in regions),
            'circularity':    np.mean([(4 * np.pi * r.area) / (r.perimeter**2)
                                        for r in regions if r.perimeter > 0]),
            'solidity':       np.mean([r.area / r.area_convex for r in regions]),
            'elongation':     np.mean([r.axis_major_length / (r.axis_minor_length + 1e-9)
                                        for r in regions]),
            'extent':         np.mean([r.area / r.area_bbox for r in regions]),
            'eccentricity':   np.mean([r.eccentricity for r in regions]),
            'edge_sharpness': edge_sharpness,
            'contrast':       contrast,
            'cnr':            cnr,
            'lesion_contrast':float(graycoprops(glcm, 'contrast').mean()),
            'energy':         float(graycoprops(glcm, 'energy').mean()),
            'correlation':    float(graycoprops(glcm, 'correlation').mean()),
            'homogeneity':    float(graycoprops(glcm, 'homogeneity').mean()),
            'asm':            float(graycoprops(glcm, 'ASM').mean()),
            'dissimilarity':  float(graycoprops(glcm, 'dissimilarity').mean()),
        }
        records.append(row)

    return pd.DataFrame(records)
