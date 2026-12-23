"""Headless worker entrypoint for queue consumers.

For research and wellness use. Not a diagnosis. The treating doctor decides.
"""

from qeeg import config
from qeeg.__init__ import analyze_eeg_file as _analyze_eeg_file


def analyze_eeg_file(
    file_path,
    recording_id=None,
    condition="EC",
    visit="baseline",
    min_duration_sec=config.DEFAULT_MIN_DURATION_SEC,
    reference_data=None,
    montage_mode=config.DEFAULT_MONTAGE_MODE,
    allow_partial_montage=None,
    notch_mode=config.DEFAULT_NOTCH_MODE,
    artifact_repair=config.DEFAULT_ARTIFACT_REPAIR,
    preview_sink=None,
) -> dict:
    """Analyse one EDF/BDF/NEDF/DSI-7 CSV file and return an eeg_result dictionary."""
    return _analyze_eeg_file(
        file_path,
        recording_id=recording_id,
        condition=condition,
        visit=visit,
        min_duration_sec=min_duration_sec,
        reference_data=reference_data,
        montage_mode=montage_mode,
        allow_partial_montage=allow_partial_montage,
        notch_mode=notch_mode,
        artifact_repair=artifact_repair,
        preview_sink=preview_sink,
    )
