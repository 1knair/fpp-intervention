"""Raw drives + assessment + approved IDs -> cleaned visits, labels and features"""
from pathlib import Path
from math import ceil
import re

import numpy as np
import pandas as pd

from src.cleaning.data_loader import extract_drive_metadata, iter_plt_chunks, TelemetryFileError
from src.cleaning.preprocessing import ANALYSIS_COLUMNS, clean_analysis_columns
from src.representation.extract_features import extract_features


RESTART_DRIVES = {11: 1, 21: 2, 22: 2}
N_FOLDS = 3
VISIT_FIELDS = {
    "T1": ("scenario_order_98b5ec", "total_err_2"),
    "T2": ("scenario_order_98b5ec_v2", "total_err_2_v2"),
    "T3": (None, "total_err_e98b9e_v2_a48deb"),
}


def load_assessments(assessment_path, id_map_path):
    """Approved ID pairs + assessment -> 1 row per record/visit"""
    id_map_df = pd.read_csv(id_map_path, dtype="string")
    if "identity_status" in id_map_df:
        id_map_df = id_map_df.loc[id_map_df.identity_status.isin(["matched", "matched_complete"])]
    id_map_df = id_map_df.rename(columns={"best_participant_id": "participant_id"})
    id_map_df = id_map_df[["participant_id", "record_id"]].dropna().copy()
    id_map_df["participant_id"] = pd.to_numeric(id_map_df.participant_id).astype(int).astype(str)
    id_map_df["record_id"] = id_map_df.record_id.str.removesuffix(".0")
    if id_map_df.participant_id.duplicated().any() or id_map_df.record_id.duplicated().any():
        raise ValueError("CHECK ID MAP: approved pairs need one participant per record")

    assessment_df = pd.read_csv(assessment_path, dtype={"record_id": "string"})
    assessment_df["record_id"] = assessment_df.record_id.str.removesuffix(".0")
    if assessment_df.duplicated(["record_id", "redcap_event_name"]).any():
        raise ValueError("CHECK ASSESSMENT: repeated record/visit rows")
    assessment_df = assessment_df.merge(id_map_df, on="record_id", validate="many_to_one")
    visit_dfs = []
    for visit, (scenario_field, score_field) in VISIT_FIELDS.items():
        number = visit[1:]
        visit_df = assessment_df.loc[assessment_df.redcap_event_name.eq(f"visit_{number}_arm_1")].copy()
        visit_df = visit_df.loc[pd.to_numeric(visit_df[f"v{number}_driving_error_sheet_complete"], errors="coerce").eq(2)]
        visit_df["visit"] = visit
        visit_df["scenario_id"] = pd.to_numeric(visit_df[scenario_field], errors="coerce") if scenario_field else 3
        visit_df["visit_date"] = pd.to_datetime(visit_df[f"v{number}_driving_error_sheet_timestamp"], errors="coerce").dt.strftime("%Y-%m-%d")
        visit_df["score_field"] = score_field
        visit_dfs.append(visit_df)
    visits_df = pd.concat(visit_dfs, ignore_index=True)
    if visits_df[["scenario_id", "visit_date"]].isna().any().any():
        raise ValueError("CHECK ASSESSMENT: completed visit missing its scenario or date")
    return visits_df


def find_raw_drives(raw_dir, visits_df):
    """Raw filenames + assessment -> drive rows; use visit folders when available"""
    if not raw_dir.is_dir(): raise FileNotFoundError(f"raw folder not found: {raw_dir}")
    rows = []
    for path in sorted(raw_dir.rglob("*")):
        if path.suffix.lower() != ".plt" or "groundsim" in str(path).lower(): continue
        match = re.fullmatch(r"FPP_Sub_(\d+)_Drive_(\d+)\.plt", path.name, flags=re.I)
        if match is None: continue
        participant, drive = str(int(match[1])), int(match[2])
        base_drive = RESTART_DRIVES.get(drive, drive)
        if base_drive not in [1, 2, 3]: continue
        path_mdata = extract_drive_metadata(path)
        candidates_df = visits_df.loc[visits_df.participant_id.eq(participant) & visits_df.scenario_id.eq(base_drive)]
        if path_mdata.visit:
            candidates_df = candidates_df.loc[candidates_df.visit.eq(path_mdata.visit)]
        if candidates_df.empty: continue
        if len(candidates_df) != 1: raise ValueError(f"CHECK RAW: ambiguous visit for {path.name}; keep visit folders")
        visit_srs = candidates_df.iloc[0]
        if path_mdata.session_date and path_mdata.session_date != visit_srs.visit_date:
            raise ValueError(f"CHECK DATE: folder and assessment disagree for {path.name}")
        rows.append({"participant_id": participant, "record_id": visit_srs.record_id,
                     "visit": visit_srs.visit, "visit_date": visit_srs.visit_date,
                     "scenario_id": base_drive, "drive_number": drive,
                     "score_field": visit_srs.score_field, "raw_path": path})
    drives_df = pd.DataFrame(rows)
    if drives_df.empty: raise ValueError("NO DRIVES: no approved assessment/raw pairs found")
    keys = ["participant_id", "visit", "drive_number"]
    if drives_df.duplicated(keys).any(): raise ValueError("CHECK RAW: multiple files for the same participant/visit/drive")
    return drives_df


def build_assignments(participant_ids, test_size, n_folds, seed):
    # SPLIT: 1 assignment : 1 person; keep their visits TOGETHER
    ids_srs = pd.Series(participant_ids, dtype="string").drop_duplicates().sort_values().reset_index(drop=True)
    assignments_df = pd.DataFrame({"participant_id": ids_srs, "split": "train/val", "fold": np.nan})
    if not 0 < test_size < 1 or n_folds < 2: raise ValueError("test fraction needs 0 to 1; folds need at least 2")
    test_count = ceil(len(assignments_df) * test_size)
    if len(assignments_df) - test_count < n_folds: raise ValueError("not enough participants for test split + folds")
    test_indices = assignments_df.sample(n=test_count, random_state=seed).index
    assignments_df.loc[test_indices, "split"] = "test"
    trainval_indices = assignments_df.loc[assignments_df.split.eq("train/val")].sample(frac=1, random_state=seed).index
    for number, index in enumerate(trainval_indices): assignments_df.loc[index, "fold"] = number % n_folds
    return assignments_df


def clean_drive(raw_path, columns, participant_id):
    # CLEAN: keep stops/reversing b/w 1st and last driving rows
    chunks = list(iter_plt_chunks(raw_path, columns))
    raw_df = pd.concat(chunks, ignore_index=True)
    driving_rows = np.flatnonzero(pd.to_numeric(raw_df.Gear, errors="coerce").eq(3))
    if len(driving_rows) == 0: raise ValueError("no active driving rows")
    telem_df = raw_df.iloc[driving_rows[0]:driving_rows[-1] + 1].copy().reset_index(drop=True)
    if not pd.to_numeric(telem_df.PartID, errors="coerce").eq(int(participant_id)).all():
        raise ValueError("participant ID in telemetry disagrees with filename")
    cleaned_df = clean_analysis_columns(telem_df)
    for column in ANALYSIS_COLUMNS: telem_df[column] = cleaned_df[column]
    telem_df["brake_force_over_170"] = cleaned_df.brake_force_over_170
    if not np.all(np.diff(telem_df["Sim Time"]) > 0): raise ValueError("clock resets inside a source file; review this recording")
    dt_srs = telem_df["Sim Time"].shift(-1) - telem_df["Sim Time"]
    if not (telem_df.Velocity.gt(1) & dt_srs.gt(0) & dt_srs.le(.1)).any(): raise ValueError("no observed movement")
    return telem_df


def join_fragments(fragment_dfs):
    """Original + restart -> visit DF; keep source clocks separate at the reset"""
    first_xy = fragment_dfs[0][["X Position", "Y Position"]].iloc[0].to_numpy(float)
    pieces = []
    next_time = 0.
    for number, fragment_df in enumerate(fragment_dfs):
        if number:
            restart_xy = fragment_df[["X Position", "Y Position"]].iloc[0].to_numpy(float)
            if np.linalg.norm(restart_xy - first_xy) < 30:
                raise ValueError("CHECK RESTART: returns to route start; review full rerun before joining")
            reset = {column: np.nan for column in fragment_df.columns}
            reset.update(source_fragment="reset_boundary", is_reset_boundary=True, visit_time_s=next_time - .5)
            pieces.append(pd.DataFrame([reset]))
        part_df = fragment_df.copy()
        part_df["source_fragment"] = "original" if number == 0 else f"restart_{number}"
        part_df["source_sim_time_s"] = part_df["Sim Time"]
        part_df["visit_time_s"] = part_df["Sim Time"] - part_df["Sim Time"].iloc[0] + next_time
        part_df["is_reset_boundary"] = False
        pieces.append(part_df)
        next_time = part_df.visit_time_s.iloc[-1] + 1
    return pd.concat(pieces, ignore_index=True)


def build_labels(drive_map_df, visits_df, field_map_df, assignments_df, score_cols):
    """1 selected drive per visit + assessment fields -> model Y and grouping columns"""
    rows = []
    assessment_df = visits_df.set_index(["record_id", "visit"], verify_integrity=True)
    for drive_row in drive_map_df.itertuples(index=False):
        assessment_srs = assessment_df.loc[(drive_row.record_id, drive_row.visit)]
        row = {"recording_id": drive_row.recording_id, "participant_id": drive_row.participant_id, "visit": drive_row.visit}
        fields_df = field_map_df.loc[field_map_df.visit.eq(drive_row.visit) & field_map_df.scenario_id.eq(drive_row.scenario_id)]
        if len(fields_df) != 35: raise ValueError("CHECK DEFINITIONS: need 35 rating fields for each visit/scenario")
        for field in fields_df.itertuples(index=False):
            value = pd.to_numeric(assessment_srs[field.field], errors="coerce")
            allowed = [0, 1, 2] if field.kind in ["safety_severity", "no_or_cued_error"] else [0, 1]
            if pd.notna(value) and value not in allowed: raise ValueError(f"CHECK RATING: unexpected answer for {field.field}")
            if pd.isna(value): row[field.rating] = np.nan
            elif field.kind == "safety_severity": row[field.rating] = value
            elif field.kind == "no_or_cued_error": row[field.rating] = float(value in [0, 2])
            else: row[field.rating] = 1 - value
        for category, short in [("attention_errors", "attn"), ("working_memory_errors", "wm"), ("reaction_time_errors", "rt"), ("executive_errors", "ef")]:
            row[category] = pd.to_numeric(assessment_srs[f"v{drive_row.visit[1:]}_{short}_err_total"], errors="coerce")
        categories = [row[c] for c in ["attention_errors", "working_memory_errors", "reaction_time_errors", "executive_errors"]]
        row["adjusted_total_errors"] = sum(categories)
        if "total_errors" in score_cols: row["total_errors"] = pd.to_numeric(assessment_srs[drive_row.score_field], errors="coerce")
        rows.append(row)
    labels_df = pd.DataFrame(rows).merge(assignments_df, on="participant_id", validate="many_to_one")
    meta_cols = ["recording_id", "participant_id", "visit", "split", "fold"]
    rating_cols = field_map_df.rating.drop_duplicates().tolist()
    return labels_df[meta_cols + rating_cols + score_cols]


def prepare_data(root, config_dir, settings_dict):
    """Raw files or saved features + assessment -> model table"""
    data_dir = root / settings_dict["data_dir"]
    raw_dir = root / settings_dict["raw_dir"]
    if data_dir.resolve().is_relative_to(raw_dir.resolve()): raise ValueError("output folder must be outside raw data")
    input_dir = data_dir / "model_inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    # FEATURES: use saved table if present; else extract from raw drives
    features_path = input_dir / "model_data.csv"
    if not features_path.is_file(): features_path = None
    visits_df = load_assessments(root / settings_dict["assessment_file"], root / settings_dict["id_map"])
    fields_df = pd.read_csv(config_dir / "rating_fields.csv")
    score_cols = pd.read_csv(config_dir / "scores.csv").score.tolist()
    source_rows = []
    drive_rows = []
    cleaning_rows = []

    if features_path is not None:
        features_df = pd.read_csv(features_path, dtype={"participant_id": "string"}, float_precision="round_trip")
        for record in features_df.recording_id:
            match = re.fullmatch(r"participant_(\d+)_(T[123])_(\d{4}-\d{2}-\d{2})_drive_(\d+)_cleaned", record)
            if match is None: raise ValueError(f"CHECK FEATURES: recording ID format not recognized: {record}")
            pid, visit, date, drive = str(int(match[1])), match[2], match[3], int(match[4])
            assessment_srs = visits_df.loc[visits_df.participant_id.eq(pid) & visits_df.visit.eq(visit)]
            if len(assessment_srs) != 1: raise ValueError(f"CHECK FEATURES: no approved assessment for {record}")
            assessment_srs = assessment_srs.iloc[0]
            if RESTART_DRIVES.get(drive, drive) != assessment_srs.scenario_id: raise ValueError(f"CHECK FEATURES: scenario mismatch for {record}")
            if date != assessment_srs.visit_date: raise ValueError(f"CHECK FEATURES: assessment date mismatch for {record}")
            drive_rows.append(dict(recording_id=record, participant_id=pid, visit=visit, visit_date=date,
                                   drive_number=drive, scenario_id=assessment_srs.scenario_id,
                                   record_id=assessment_srs.record_id, score_field=assessment_srs.score_field,
                                   label_status="matched"))
        # ANOVA: keep approved assessments even when features are missing
        seen_visits = {(r["participant_id"], r["visit"]) for r in drive_rows}
        for visit in visits_df.itertuples(index=False):
            if (visit.participant_id, visit.visit) in seen_visits: continue
            record = f"participant_{int(visit.participant_id):03}_{visit.visit}_{visit.visit_date}_drive_{int(visit.scenario_id)}_cleaned"
            drive_rows.append(dict(recording_id=record, participant_id=visit.participant_id, visit=visit.visit,
                                   visit_date=visit.visit_date, drive_number=int(visit.scenario_id), scenario_id=visit.scenario_id,
                                   record_id=visit.record_id, score_field=visit.score_field, label_status="matched"))
    else:
        drives_df = find_raw_drives(raw_dir, visits_df)
        columns = pd.read_csv(config_dir / "telemetry_columns.csv", nrows=0).columns.tolist()
        for _, visit_drives_df in drives_df.groupby(["participant_id", "visit"], sort=True):
            visit_drives_df = visit_drives_df.sort_values("drive_number")
            selected = visit_drives_df.iloc[-1]
            record = f"participant_{int(selected.participant_id):03}_{selected.visit}_{selected.visit_date}_drive_{int(selected.drive_number)}_cleaned"
            drive_row = selected.drop(labels=["raw_path"]).to_dict()
            drive_row.update(recording_id=record, label_status="matched")
            drive_rows.append(drive_row)
            original_drive = RESTART_DRIVES.get(int(selected.drive_number))
            if original_drive is not None and original_drive not in visit_drives_df.drive_number.tolist():
                cleaning_rows.append(dict(recording_id=record, status="excluded", reason="restart is missing its original recording"))
                print("SKIPPED: restart is missing its original recording", record, flush=True)
                continue
            fragment_dfs = []
            failed = False
            for source in visit_drives_df.itertuples(index=False):
                print("cleaning", source.raw_path.name, flush=True)
                try:
                    telem_df = clean_drive(source.raw_path, columns, source.participant_id)
                except (TelemetryFileError, pd.errors.ParserError, OSError, ValueError) as error:
                    cleaning_rows.append(dict(recording_id=record, source=str(source.raw_path), status="excluded", reason=str(error)))
                    print("SKIPPED:", source.raw_path.name, error, flush=True)
                    failed = True
                    continue
                fragment_dfs.append(telem_df)
                cleaning_rows.append(dict(recording_id=record, source=str(source.raw_path), status="cleaned", rows=len(telem_df)))
            # SKIP: bad fragment - exclude visit features; log reason and keep going
            if failed or not fragment_dfs: continue
            if len(fragment_dfs) > 1:
                print("joining checkpoint fragments", record, flush=True)
                telem_df = join_fragments(fragment_dfs)
                folder = data_dir / "joined_visits"
            else:
                telem_df = fragment_dfs[0]
                folder = data_dir / "cleaned_full_motion"
            folder.mkdir(parents=True, exist_ok=True)
            output_path = folder / f"{record}.csv"
            telem_df.to_csv(output_path, index=False)
            source_rows.append(dict(recording_id=record, output_path=str(output_path.resolve())))

    drive_map_df = pd.DataFrame(drive_rows)
    if drive_map_df.empty: raise ValueError("NO INPUTS: no approved visits found")
    if drive_map_df.recording_id.duplicated().any(): raise ValueError("CHECK INPUTS: repeated visit rows")
    # SPLIT: settings apply to saved features too; only split/fold cols change
    assignments_df = build_assignments(drive_map_df.participant_id, float(settings_dict["test_size"]), N_FOLDS, int(settings_dict["split_seed"]))
    label_drives_df = drive_map_df
    if features_path is not None: label_drives_df = drive_map_df.loc[drive_map_df.recording_id.isin(features_df.recording_id)]
    labels_df = build_labels(label_drives_df, visits_df, fields_df, assignments_df, score_cols)
    if features_path is None:
        labels_df = labels_df.loc[labels_df.recording_id.isin([r["recording_id"] for r in source_rows])]
    if labels_df.empty: raise ValueError("NO TELEMETRY: no selected source could be cleaned")


    # SAVE: replace prepared data/features; analysis results get separate timestamped folders
    drive_map_df.to_csv(input_dir / "drive_mapping.csv", index=False)
    fields_df.to_csv(input_dir / "question_labels.csv", index=False)
    assignments_df.to_csv(input_dir / "participant_assignments.csv", index=False)
    labels_df.to_csv(input_dir / "model_labels.csv", index=False, float_format="%.17g")
    sources_dir = data_dir / "joined_visits"
    sources_dir.mkdir(exist_ok=True)
    if features_path is None:
        pd.DataFrame(cleaning_rows).to_csv(data_dir / "cleaning_report.csv", index=False)
        pd.DataFrame(source_rows, columns=["recording_id", "output_path"]).to_csv(sources_dir / "visit_sources.csv", index=False)
    return extract_features(root=root, config_dir=config_dir, data_dir=data_dir, features_path=features_path)
