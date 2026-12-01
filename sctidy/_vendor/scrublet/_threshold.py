"""Histogram minimum threshold used by Scrublet's automatic call_doublets.

Ported from scikit-image 0.26.0 (Copyright 2009-2022 the scikit-image team;
skimage/filters/thresholding.py BSD-2-Clause, skimage/exposure/exposure.py
BSD-3-Clause; see skimage.LICENSE.txt). Functions ported: threshold_minimum,
_validate_image_histogram and the 1-D (channel_axis=None) path of
exposure.histogram. Modifications: only the flattened, source_range='image',
unnormalised histogram path is retained; no other behaviour change.
"""
import numpy as np
from scipy import ndimage as ndi

__all__ = ['threshold_minimum']


def _offset_array(arr, low_boundary, high_boundary):
    if low_boundary < 0:
        offset = low_boundary
        dyn_range = high_boundary - low_boundary
        offset_dtype = np.promote_types(
            np.min_scalar_type(dyn_range), np.min_scalar_type(low_boundary))
        if arr.dtype != offset_dtype:
            arr = arr.astype(offset_dtype)
        arr = arr - offset
    return arr


def _histogram(image, nbins):
    """skimage.exposure.histogram(image, nbins, source_range='image')."""
    image = np.asarray(image).flatten()
    if np.issubdtype(image.dtype, np.integer):
        image_min = int(image.min().astype(np.int64))
        image_max = int(image.max().astype(np.int64))
        bin_centers = np.arange(image_min, image_max + 1)
        image = _offset_array(image, image_min, image_max)
        hist = np.bincount(image.ravel(), minlength=image_max - min(image_min, 0) + 1)
        hist = hist[max(image_min, 0):]
    else:
        hist, bin_edges = np.histogram(image, bins=nbins, range=None)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    return hist, bin_centers


def _validate_image_histogram(image, hist, nbins=None):
    if image is None and hist is None:
        raise Exception("Either image or hist must be provided.")
    if hist is not None:
        if isinstance(hist, (tuple, list)):
            counts, bin_centers = hist
        else:
            counts = hist
            bin_centers = np.arange(counts.size)
        if counts[0] == 0 or counts[-1] == 0:
            cond = counts > 0
            start = np.argmax(cond)
            end = cond.size - np.argmax(cond[::-1])
            counts, bin_centers = counts[start:end], bin_centers[start:end]
    else:
        counts, bin_centers = _histogram(np.asarray(image).reshape(-1), nbins)
    return counts.astype('float32', copy=False), bin_centers


def threshold_minimum(image=None, nbins=256, max_num_iter=10000, *, hist=None):
    """Return threshold value based on the minimum method (skimage semantics)."""

    def find_local_maxima_idx(hist):
        # scipy.signal.argrelmax fails on plateaus
        maximum_idxs = list()
        direction = 1
        for i in range(hist.shape[0] - 1):
            if direction > 0:
                if hist[i + 1] < hist[i]:
                    direction = -1
                    maximum_idxs.append(i)
            else:
                if hist[i + 1] > hist[i]:
                    direction = 1
        return maximum_idxs

    counts, bin_centers = _validate_image_histogram(image, hist, nbins)
    smooth_hist = counts.astype('float32', copy=False)
    for counter in range(max_num_iter):
        smooth_hist = ndi.uniform_filter1d(smooth_hist, 3)
        maximum_idxs = find_local_maxima_idx(smooth_hist)
        if len(maximum_idxs) < 3:
            break
    if len(maximum_idxs) != 2:
        raise RuntimeError('Unable to find two maxima in histogram')
    elif counter == max_num_iter - 1:
        raise RuntimeError('Maximum iteration reached for histogram' 'smoothing')
    threshold_idx = np.argmin(smooth_hist[maximum_idxs[0]: maximum_idxs[1] + 1])
    return bin_centers[maximum_idxs[0] + threshold_idx]
