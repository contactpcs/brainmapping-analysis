"""Actionable typed error taxonomy for ingestion, validation, and QC failures."""


class PipelineError(Exception):
    """Base structured error with machine-readable code and user-facing guidance."""

    error_code = "POOR_SIGNAL_QUALITY"
    title = "Analysis Failed"
    default_action = "Review the recording and try again."
    http_status = 422

    def __init__(
        self,
        message,
        *,
        error_code=None,
        title=None,
        details=None,
        suggested_action=None,
        http_status=None,
        bad_channels=(),
        quality_pct=None,
        clean_seconds=None,
        qc=None,
    ):
        super().__init__(message)
        if error_code is not None:
            self.error_code = error_code
        if title is not None:
            self.title = title
        self.message = str(message)
        self.details = details
        self.suggested_action = suggested_action if suggested_action is not None else self.default_action
        if http_status is not None:
            self.http_status = http_status
        self.bad_channels = list(bad_channels)
        self.quality_pct = quality_pct
        self.clean_seconds = clean_seconds
        self.qc = qc

    def to_dict(self):
        return {
            "error_code": self.error_code,
            "title": self.title,
            "message": self.message,
            "details": self.details,
            "suggested_action": self.suggested_action,
        }


class UnsupportedFormatError(PipelineError):
    error_code = "UNSUPPORTED_FORMAT"
    title = "Unsupported File Format"
    default_action = "Upload a valid .edf, .bdf, .nedf, or DSI-7 .csv recording."
    http_status = 415


class CorruptHeaderError(PipelineError):
    error_code = "CORRUPT_HEADER"
    title = "Corrupt or Unreadable Header"
    default_action = "Re-export the recording from the EEG acquisition software and verify the file is not truncated or zeroed."
    http_status = 422


class InsufficientDurationError(PipelineError):
    error_code = "INSUFFICIENT_DURATION"
    title = "Insufficient Recording Duration"
    default_action = "Upload a longer recording or lower min_duration if evaluating a short test clip."
    http_status = 422


class PoorSignalQualityError(PipelineError):
    error_code = "POOR_SIGNAL_QUALITY"
    title = "Poor Signal Quality"
    default_action = "Check electrode impedance and motion artifacts, or re-record the session."
    http_status = 422


class MontageError(PipelineError):
    error_code = "MONTAGE_ERROR"
    title = "Montage Validation Error"
    default_action = "Verify the file contains recognizable standard 10-20 EEG channel labels."
    http_status = 422
