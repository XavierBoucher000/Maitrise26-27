from pathlib import Path

from core import study_layout


def test_discover_cycles_pairs_qspect_and_wbp_folders(tmp_path):
    patient = tmp_path / "p8"
    (patient / "2026-06__Studies").mkdir(parents=True)
    (patient / "2026-06__Studies_WBP").mkdir()
    (patient / "notes").mkdir()

    cycles = study_layout.discover_cycles(tmp_path)

    assert cycles == [
        study_layout.CycleDataset(
            "p8",
            "2026-06__Studies",
            patient / "2026-06__Studies",
            patient / "2026-06__Studies_WBP",
        )
    ]


def test_discover_cycles_uses_cycle_folder_when_wbp_is_not_separate(tmp_path):
    patient = tmp_path / "p17"
    cycle = patient / "2026-09__Studies"
    cycle.mkdir(parents=True)

    cycles = study_layout.discover_cycles(tmp_path)

    assert cycles == [study_layout.CycleDataset("p17", cycle.name, cycle, cycle)]


def test_cycle_inventory_reports_empty_declared_qspect_export(tmp_path):
    cycle = tmp_path / "p17" / "2026-10__Studies"
    empty_day3 = cycle / (
        "7829-P-017_(C2-J3)_PT_2026-10-30_092156_"
        "WB.QSPECT.Day3_n232__00000"
    )
    empty_day3.mkdir(parents=True)
    (cycle / "7829-P-017_(C2-J3)_CT_2026-10-30_CT_n224__00000").mkdir()
    dataset = study_layout.CycleDataset("p17", cycle.name, cycle, cycle)

    inventory = study_layout.cycle_inventory(dataset)

    assert inventory["qspect_complete_timepoints"] == 0
    assert inventory["qspect_incomplete_timepoints"] == 1
    assert inventory["qspect_details"] == [
        {
            "label": "Day3",
            "actual_files": 0,
            "expected_files": 232,
            "complete": False,
        }
    ]
    assert inventory["complete_for_full_pipeline"] is False


def test_qspect_day_key_matches_complete_and_empty_export_labels():
    assert study_layout._qspect_day_key("WB QSPECT Day3") == "day3"
    assert study_layout._qspect_day_key("Day 03") == "day3"
    assert study_layout._qspect_day_key("WB QSPECT") is None
