"""
Data loading and preprocessing utilities for breast ultrasound segmentation.

Supports three datasets:
  - BrEaST  : training set, mask keyword = 'tumor'
  - BUSI    : training set, mask keyword = 'mask'
  - BUID    : test set,     mask keyword = 'Mask'

Excluded cases (no valid mask in BrEaST): 045, 061, 209, 213, other
"""

import cv2
import numpy as np
from glob import glob
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Image / mask readers
# ---------------------------------------------------------------------------

def load_image(path: str, size: int, grayscale: bool = True) -> np.ndarray:
    """Read and preprocess a single image.

    Args:
        path: File path.
        size: Target spatial size (square resize).
        grayscale: Convert to grayscale when True (default).

    Returns:
        float64 array in [0, 1], shape (size, size) if grayscale else (size, size, 3).
    """
    image = cv2.imread(path)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    if grayscale:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image / 255.0


def load_mask(path: str, size: int) -> np.ndarray:
    """Read and preprocess a single binary mask.

    Always returns a grayscale image normalised to [0, 1].
    """
    image = cv2.imread(path)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image / 255.0


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

_EXCLUDED_SUBSTRINGS = ('other', '061', '209', '045', '213')  # no valid mask (there's no cancer)


def load_data(
    root_path: str,
    size: int,
    maskname: str,
    return_cases: bool = False,
    grayscale: bool = True,
) -> tuple:
    """Load all images and masks from a directory glob pattern.

    Images and masks are matched by sort order: every image is followed
    immediately by its mask file(s) in the sorted directory listing.
    Multi-mask images (BrEaST 'other' masks) are merged via logical OR.

    Args:
        root_path: Glob pattern, e.g. ``'dataset/train/*'``.
        size: Resize target (square).
        maskname: Substring used to identify mask files (e.g. 'tumor', 'Mask').
        return_cases: When True also return a list of 'Benign'/'Malignant' labels
                      (requires BUID folder naming convention).
        grayscale: Load images in grayscale (default True).

    Returns:
        images : ndarray, shape (N, size, size, 1)
        masks  : ndarray, shape (N, size, size, 1)
        cases  : list[str] — only when *return_cases* is True
    """
    images, masks, cases = [], [], []
    pending_mask = False  # True while we expect more masks for the current image

    for path in sorted(glob(root_path)):
        if maskname in path:
            img = load_mask(path, size)
            if pending_mask:
                # Merge additional mask into the previous one
                masks[-1] = np.array((masks[-1] + img) > 0.5, dtype=np.float64)
            else:
                masks.append(img)
                pending_mask = True
        elif not any(sub in path for sub in _EXCLUDED_SUBSTRINGS):
            img = load_image(path, size, grayscale=grayscale)
            images.append(img)
            pending_mask = False

            if return_cases:
                if 'Benign' in path:
                    cases.append('Benign')
                elif 'Malignant' in path:
                    cases.append('Malignant')
                else:
                    cases.append('Unknown')

    images = np.expand_dims(np.array(images), axis=-1)
    masks = np.expand_dims(np.array(masks), axis=-1)

    if return_cases:
        return images, masks, cases
    return images, masks


# ---------------------------------------------------------------------------
# High-level dataset factory
# ---------------------------------------------------------------------------

def load_dataset(
    train_dataset: str = 'BrEaST-Lesions_USG-images_and_masks/*',
    train_mask: str = 'tumor',
    test_dataset: str = 'test_dataset/*',
    test_mask: str = 'Mask',
    size: int = 224,
) -> tuple:
    """Build train and test splits ready for model.fit().

    Args:
        train_dataset: Glob for training images + masks.
        train_mask   : Mask keyword for the training set.
        test_dataset : Glob for test images + masks.
        test_mask    : Mask keyword for the test set.
        size         : Image size (default 224).

    Returns:
        train_images, train_masks, test_images, test_masks — all ndarray.
    """
    train_images, train_masks = load_data(train_dataset, size, maskname=train_mask)
    test_images, test_masks = load_data(test_dataset, size, maskname=test_mask)
    return train_images, train_masks, test_images, test_masks


def load_dataset_with_val(
    train_dataset: str,
    train_mask: str,
    test_dataset: str,
    test_mask: str,
    size: int = 224,
    val_split: float = 0.15,
    random_state: int = 42,
) -> tuple:
    """Like :func:`load_dataset` but also creates a validation split.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    X_train_full, y_train_full, X_test, y_test = load_dataset(
        train_dataset, train_mask, test_dataset, test_mask, size
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=val_split,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# K-fold splitter
# ---------------------------------------------------------------------------

def kfold_split(X: np.ndarray, y: np.ndarray, k: int = 5) -> tuple:
    """Split arrays into *k* equal-sized folds for cross-validation.

    Returns:
        X_folds : list of k sub-arrays
        y_folds : list of k sub-arrays
    """
    return np.array_split(X, k), np.array_split(y, k)
