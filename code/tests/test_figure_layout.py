from pathlib import Path

import pytest

from core import figure_layout


def test_patient_cycle_dir_uses_script_patient_cycle_hierarchy():
    assert figure_layout.patient_cycle_dir(
        Path("analysis.py"), "p8", "2026-06__Studies"
    ) == (
        figure_layout.FIG_ROOT
        / "other"
        / "analysis"
        / "p8"
        / "2026-06__Studies"
    )


def test_shared_dir_is_not_assigned_to_a_patient():
    assert figure_layout.shared_dir("hu_calibration.py") == (
        figure_layout.FIG_ROOT / "other" / "hu_calibration" / "shared"
    )


def test_known_analysis_is_routed_to_scientific_category():
    assert figure_layout.patient_cycle_dir(
        "planar_qspect_profile_crop.py", "p17", "2026-09__Studies"
    ) == (
        figure_layout.FIG_ROOT
        / "crop_alignment"
        / "planar_qspect_profile_crop"
        / "p17"
        / "2026-09__Studies"
    )


def test_qspect_only_and_mirrored_reference_outputs_have_distinct_roots():
    models = figure_layout.FIG_ROOT / "models"
    paired = models / "urine_et_qspect"
    assert figure_layout.shared_dir("patient_sensitivity_qspect_slopes") == paired / "qspect"
    assert figure_layout.analysis_dir("patient_sensitivity_urine_target") == paired / "urine"
    assert figure_layout.analysis_dir("patient_sensitivity_urine_generalized") == paired / "urine"
    assert figure_layout.shared_dir("patient_sensitivity_generalized") == (
        models / "qspect_uniquement" / "patient_sensitivity_generalized" / "shared"
    )
    assert figure_layout.analysis_dir("presentation_model_figures") == (
        paired / "comparaison_directe" / "presentation_summary"
    )
    assert figure_layout.analysis_dir("explore_wide_spectrum_ratios") == (
        models / "exploratoire" / "explore_wide_spectrum_ratios"
    )


@pytest.mark.parametrize("value", ["patient", "patient_x", "subject11"])
def test_invalid_patient_identifier_is_rejected(value):
    with pytest.raises(ValueError):
        figure_layout.patient_cycle_dir("analysis.py", value, "2026-05__Studies")


@pytest.mark.parametrize("value", ["cycle1", "2026-05", "Studies"])
def test_invalid_cycle_identifier_is_rejected(value):
    with pytest.raises(ValueError):
        figure_layout.patient_cycle_dir("analysis.py", "p11", value)
