"""Regional count and CTAC metrics on a common crop for density-based DTCFs."""

from __future__ import annotations

import numpy as np

from core import planar_processing
from corrections.dead_time.dtcf_two_zone_hotspot import hot_zone_percentile_bands


def fov_shares(ref: dict, first: int, height: int) -> dict[int, np.ndarray]:
    """Return exclusive additive per-FOV row shares, splitting overlaps equally."""
    ids, membership = [], []
    for field in ref["mapped_fovs"]:
        ids.append(int(field["fov"].scan_index))
        start = max(0, int(field["row_top"]) - first)
        stop = min(height, int(field["row_bottom"]) - first)
        covered = np.zeros(height, dtype=bool)
        if start < stop:
            covered[start:stop] = True
        membership.append(covered)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Champs absents ou numéros de champ non uniques.")
    membership = np.asarray(membership)
    coverage = membership.sum(axis=0)
    saved = np.asarray(ref["coverage_count"])[first:first + height]
    if np.any(coverage == 0) or not np.array_equal(coverage, saved):
        raise ValueError("La géométrie des champs ne ferme pas sur le crop commun.")
    return dict(zip(ids, membership / coverage))


def measure_regions(observed: np.ndarray, corrected: dict[str, np.ndarray], ref: dict,
                    first: int, wide: np.ndarray | None, ct_factor: np.ndarray | None,
                    dwell_s: float) -> tuple[list[dict], np.ndarray | None]:
    """Report absolute counts, relative gains and differences on identical supports."""
    shape = observed.shape
    if (observed.ndim != 2 or not np.all(np.isfinite(observed)) or np.any(observed < 0)
            or observed.sum() <= 0):
        raise ValueError("Comptes primaires non valides dans le crop commun.")
    if any(image.shape != shape or not np.all(np.isfinite(image)) for image in corrected.values()):
        raise ValueError("Les images corrigées doivent partager le même crop fini.")
    if ct_factor is not None and (ct_factor.shape != shape or np.any(~np.isfinite(ct_factor))
                                  or np.any(ct_factor <= 0)):
        raise ValueError("La carte CTAC ne couvre pas le crop commun.")
    shares = fov_shares(ref, first, shape[0])
    hot = None
    if wide is not None:
        if wide.shape[1] != shape[1] or first + shape[0] > wide.shape[0]:
            raise ValueError("Le masque large spectre et le planaire ne correspondent pas.")
        # Same selection as as_pixel_timepoint: top 10% of active full-image pixels.
        hot_full = hot_zone_percentile_bands(
            wide, 0, wide.shape[0], cumulative_percentages=(10.0,),
        ) > 0
        hot = hot_full[first:first + shape[0]]
    zones = {"chaud": hot, "hors_chaud": ~hot} if hot is not None else {}
    masks = {(None, "total"): np.ones((shape[0], 1))}
    masks.update({(None, label): pixels for label, pixels in zones.items()})
    for number, share in shares.items():
        masks[number, "total"] = share[:, None]
        masks.update({(number, label): share[:, None] * pixels for label, pixels in zones.items()})

    def gain(after: float, before: float) -> float:
        return 100.0 * (after / before - 1) if before > 0 else np.nan

    def activity(image: np.ndarray, ct_weights: np.ndarray | None) -> float:
        if ct_weights is None:
            return np.nan
        return planar_processing.counts_to_activity_mbq(float(np.sum(image * ct_weights)), dwell_s)

    records = []
    total_before = float(observed.sum())
    for (number, label), weights in masks.items():
        counts_0 = float(np.sum(observed * weights))
        counts_fov = float(np.sum(corrected["siemens"] * weights))
        ct_weights = None if ct_factor is None else ct_factor * weights
        activity_0 = activity(observed, ct_weights)
        activity_fov = activity(corrected["siemens"], ct_weights)
        for method, image in corrected.items():
            counts = float(np.sum(image * weights))
            mbq = activity(image, ct_weights)
            records.append({
                "fov": number, "zone": label, "methode": method,
                "comptes_sans_dtcf": counts_0, "comptes_corriges": counts,
                "comptes_ajoutes": counts - counts_0,
                "gain_comptes_pct": gain(counts, counts_0),
                "contribution_au_gain_total_pp": 100 * (counts - counts_0) / total_before,
                "ecart_gain_comptes_vs_siemens_pp": (
                    100 * (counts - counts_fov) / counts_0 if counts_0 > 0 else np.nan
                ),
                "ecart_comptes_corriges_vs_siemens": counts - counts_fov,
                "activite_sans_dtcf_mbq": activity_0, "activite_corrigee_mbq": mbq,
                "activite_ajoutee_mbq": mbq - activity_0,
                "gain_activite_pct": gain(mbq, activity_0),
                "ecart_gain_activite_vs_siemens_pp": (
                    100 * (mbq - activity_fov) / activity_0 if activity_0 > 0 else np.nan
                ),
            })
    return records, hot
