# Behrad project
"""Nuclei segmentation: background correction -> Otsu -> distance-transform watershed."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation, feature


@dataclass
class SegResult:
    labels: np.ndarray
    count: int
    props: list          # skimage regionprops
    features: dict       # aggregate morphology


def segment_nuclei(img, min_area=25, sigma=1.0, bg_sigma=25, min_distance=6):
    img = img.astype(float)
    # 1. flatten uneven illumination
    flat = img - ndi.gaussian_filter(img, bg_sigma)
    flat = ndi.gaussian_filter(flat, sigma)
    # 2. threshold
    thr = filters.threshold_otsu(flat)
    mask = flat > thr
    mask = morphology.remove_small_objects(mask, max_size=min_area - 1)
    mask = ndi.binary_fill_holes(mask)
    mask = morphology.opening(mask, morphology.disk(1))
    # 3. split touching nuclei
    dist = ndi.distance_transform_edt(mask)
    dist_s = ndi.gaussian_filter(dist, 1.0)
    peaks = feature.peak_local_max(dist_s, min_distance=min_distance, labels=measure.label(mask),
                                   exclude_border=False)
    markers = np.zeros_like(mask, dtype=int)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = segmentation.watershed(-dist_s, markers, mask=mask)
    labels = morphology.remove_small_objects(labels, max_size=min_area - 1)
    labels, _, _ = segmentation.relabel_sequential(labels)
    props = measure.regionprops(labels, intensity_image=img)
    return SegResult(labels, len(props), props, morphology_features(props))


def morphology_features(props):
    """Apoptosis-like nuclei: small + bright (condensed chromatin)."""
    if not props:
        return dict(mean_area=np.nan, mean_solidity=np.nan, mean_intensity=np.nan, apoptotic_frac=np.nan)
    area = np.array([p.area for p in props])
    sol = np.array([p.solidity for p in props])
    inten = np.array([p.intensity_mean for p in props])
    apop = (area < 0.6 * np.median(area)) & (inten > np.median(inten))
    return dict(mean_area=float(area.mean()), mean_solidity=float(sol.mean()),
                mean_intensity=float(inten.mean()), apoptotic_frac=float(apop.mean()))
