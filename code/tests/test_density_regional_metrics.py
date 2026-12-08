from types import SimpleNamespace

import numpy as np
import pytest

from corrections.dead_time.density_regional_metrics import measure_regions


def test_hot_zone_and_fov_shares_both_reconstruct_total_with_and_without_ctac():
    observed = np.array([[10., 11.], [20., 18.], [40., 30.]])
    wide = np.array([[1000., 10000.], [1., 2.], [3., 4.], [900., 800.]])
    ct = np.array([[1., 1.], [2., 2.], [9., 9.]])
    ref = {"mapped_fovs": [
        {"fov": SimpleNamespace(scan_index=1), "row_top": 1, "row_bottom": 3},
        {"fov": SimpleNamespace(scan_index=2), "row_top": 2, "row_bottom": 4},
    ], "coverage_count": [0, 1, 2, 1]}
    corrected = {"siemens": observed * 1.02, "test": observed * np.array([[1.], [1.], [1.1]])}
    records, hot = measure_regions(observed, corrected, ref, 1, wide, ct, 30.0)
    r = {(v["fov"], v["zone"]): v for v in records if v["methode"] == "test"}
    # The richest pixels are outside the crop, and the selected mask is not reranked.
    assert not hot.any()
    assert r[None, "chaud"]["comptes_sans_dtcf"] == 0
    assert np.isnan(r[None, "chaud"]["gain_comptes_pct"])
    for key in ("comptes_corriges", "activite_corrigee_mbq", "contribution_au_gain_total_pp"):
        assert r[1, "total"][key] + r[2, "total"][key] == pytest.approx(r[None, "total"][key])
        assert r[None, "chaud"][key] + r[None, "hors_chaud"][key] == pytest.approx(r[None, "total"][key])
    total = r[None, "total"]
    assert total["gain_comptes_pct"] == pytest.approx(100 * 7 / observed.sum())
    assert total["gain_activite_pct"] == pytest.approx(100 * (7 * 9) / np.sum(observed * ct))
    assert total["ecart_gain_comptes_vs_siemens_pp"] == pytest.approx(total["gain_comptes_pct"] - 2)


def test_missing_ctac_keeps_regional_counts():
    observed = np.ones((2, 2))
    ref = {"mapped_fovs": [
        {"fov": SimpleNamespace(scan_index=1), "row_top": 0, "row_bottom": 2},
    ], "coverage_count": [1, 1]}
    records, _ = measure_regions(observed, {"siemens": observed * 1.02}, ref, 0, None, None, 30)
    assert records[0]["gain_comptes_pct"] == pytest.approx(2)
    assert np.isnan(records[0]["activite_corrigee_mbq"])
