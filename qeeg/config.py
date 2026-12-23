"""Fixed pipeline settings. Changing any value requires a new PIPELINE_VERSION."""

PIPELINE_VERSION = "0.7.0"
RANDOM_STATE = 42
DISCLAIMER = "For research and wellness use. Not a diagnosis. The treating doctor decides."
VALID_CONDITIONS = ("EC", "EO")
VALID_VISITS = ("baseline", "followup")
SUPPORTED_FORMATS = (".edf", ".bdf", ".nedf", ".csv")

# Strict clinical set (PRD default).
REQUIRED_CHANNELS_1020 = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
    "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
)
CANONICAL_19_CHANNELS = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz",
)
# Neuroelectrics Enobio 20 10-10 montage, for research recordings only.
REQUIRED_CHANNELS_RESEARCH_1010 = (
    "AF3", "AF4", "F7", "F3", "Fz", "F4", "F8", "FC5", "C3", "Cz",
    "C4", "FC6", "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
)
MONTAGE_CHANNELS = {
    "standard_1020": REQUIRED_CHANNELS_1020,
    "research_1010": REQUIRED_CHANNELS_RESEARCH_1010,
}
DEFAULT_MONTAGE_MODE = "standard_1020"
LEGACY_LABELS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
ALLOW_PARTIAL_MONTAGE = True
PARTIAL_CAR_MIN_CHANNELS = 16

# Step 1: load and check
DEFAULT_MIN_DURATION_SEC = 240.0
MIN_DURATION_FLOOR_SEC = 60.0  # step 5 needs this much clean data
STARTUP_TRIM_HP_SEC = 5.0  # trim startup transient on DSI-7 CSVs with online HP filter
LOW_PASS_WARNING_HZ = 40.0  # warn when pre-applied LP attenuates below 40 Hz
# Bad channels are judged on a band-passed copy, in short windows, so that eye
# blinks and isolated transients do not condemn a healthy channel before ICA.
CHECK_L_FREQ, CHECK_H_FREQ = 1.0, 40.0
CHECK_WINDOW_S = 2.0
FLAT_STD_V = 0.5e-6  # whole channel
FLAT_PTP_V = 1.0e-6  # per window
NOISY_STD_V = 100e-6  # median window std
NOISY_PTP_V = 150e-6  # per window
SPIKE_PTP_V = 500e-6  # per window
MAX_FLAT_FRACTION = 0.5
MAX_NOISY_FRACTION = 0.5
MAX_SPIKE_FRACTION = 0.2
# Intermittent pops, relative to the cap's own baseline (median window peak-to-peak).
POP_MIN_PTP_V = 100e-6
POP_CAP_MULTIPLE = 4.0
MAX_POP_FRACTION = 0.15
MAX_BAD_CHANNELS = 3

# Step 2: standardise & mains-noise detection
SFREQ = 250.0
NOTCH_HZ = 50.0
L_FREQ, H_FREQ = 1.0, 40.0
VALID_NOTCH_MODES = ("auto", "50", "60", "none")
DEFAULT_NOTCH_MODE = "auto"
MAINS_CANDIDATES_HZ = (50.0, 60.0)
MAINS_BAND_HALF_WIDTH_HZ = 1.0
MAINS_FLANK_INNER_HZ = 2.0
MAINS_FLANK_OUTER_HZ = 4.0
MAINS_SNR_THRESHOLD = 3.0

# Step 3: optional artifact repair (ICA / AutoReject)
VALID_ARTIFACT_REPAIR_METHODS = ("none", "ica", "autoreject")
DEFAULT_ARTIFACT_REPAIR = "none"
ICA_COMPONENTS = 15
ICA_MAX_ITER = 500
EOG_CHANNEL_PAIRS = (("Fp1", "Fp2"), ("AF3", "AF4"))  # first pair present is used
EOG_THRESHOLD = 3.0
POSTERIOR_GUARD_CHANNELS = ("O1", "O2", "Pz")
ICALABEL_CONFIDENCE_THRESHOLD = 0.7

# Steps 4-5: epochs and quality
LOW_RETENTION_PCT = 60.0  # warn below this; does not fail the recording
EPOCH_S = 2.0
REJECT_PTP_V = 150e-6
MIN_CLEAN_S = 60.0

# Step 6: spectrum
N_FFT = 500
N_OVERLAP = 250
WINDOW = "hamming"
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
TOTAL_BAND = (1, 40)

# Step 7: measures
ASYMMETRY_PAIR = ("F3", "F4")  # (left, right)
FRONTAL = ("Fz", "F3", "F4")
POSTERIOR = ("O1", "O2", "Pz")
PAF_BAND = (7, 13)
MEASURES = (
    "frontal_alpha_asymmetry",
    "theta_alpha_ratio",
    "alpha_power",
    "beta_power",
    "peak_alpha_frequency",
)

# Steps 8-9: scoring
MIN_REFERENCE_N = 10
TYPICAL_Z, CLEAR_Z = 1.5, 2.5
DECIMALS = 4

# Phase 2: within-subject comparison (Post - Baseline)
COMPARE_DELTA_LIMITS = {"rel_alpha": 0.30, "rel_theta": 0.25}
COMPARE_PCT_CHANGE_MIN_BASE = {"frontal_alpha_asymmetry": 0.05, "default": 1e-6}
COMPARE_DIRECTION_EPS = 1e-4
COMPARE_LOW_CLEAN_EPOCHS = 30
COMPARE_DURATION_DIFF_PCT = 20.0
COMPARE_PSD_GRID_STEP_HZ = 0.5
CORE_BIOMARKER_SITES = ("F3", "F4", "Fz", "O1", "O2", "Pz")

# Phase 2.5: multi-visit patient timeline storage
STORAGE_SCHEMA_VERSION = "1.0"
DEFAULT_DB_PATH = "data/qeeg_visits.db"
DB_PATH_ENV_VAR = "ANAVA_DB_PATH"
MAX_SUMMARY_JSON_BYTES = 512 * 1024
RAW_PAYLOAD_KEYS = (
    "raw_data",
    "raw_bytes",
    "edf_bytes",
    "waveforms",
    "raw_waveform",
    "traces",
    "data_matrix",
    "samples",
)
PATIENT_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"

# Phase 3: visualization polish, waveform preview cache & PSD dB settings
PREVIEW_TARGET_SFREQ_HZ = 125.0
PREVIEW_MAX_ENTRIES = 8
PREVIEW_TTL_SECONDS = 1800
PREVIEW_DEFAULT_WINDOW_S = 10.0
PREVIEW_MAX_WINDOW_S = 30.0
PSD_DB_FLOOR_EPS = 1e-12
TOPOMAP_ALPHA_RANGE = (0.0, 0.80)
TOPOMAP_THETA_RANGE = (0.0, 0.50)

# Phase 4: ANAVA-branded PDF report tokens & batch CSV schema
LOGO_PATH_ENV_VAR = "ANAVA_LOGO_PATH"
DEFAULT_LOGO_PATH = "demo/assets/anava_logo.png"

REPORT_ORG_NAME = "ANAVA CLINICS PRIVATE LIMITED"
REPORT_EMAIL = "contact@anavaclinics.com"
REPORT_PHONE = "+91 724-9310743"
REPORT_WEBSITE = "www.anavaclinics.com"
REPORT_CONTACT_LINE = f"{REPORT_EMAIL}  ·  {REPORT_PHONE}  ·  {REPORT_WEBSITE}"
REPORT_NOTICE = "Descriptive research prototype - not for clinical diagnosis"

REPORT_BRAND_BAR = (
    (0.40, "#B3D2C7"),  # sage-100
    (0.30, "#84B0A3"),  # sage-300
    (0.25, "#4A8774"),  # pine
    (0.05, "#C08090"),  # rose
)

REPORT_COLORS = {
    "sage_100": "#B3D2C7",
    "sage_300": "#84B0A3",
    "pine": "#4A8774",
    "pine_ink": "#2F6655",
    "rose": "#C08090",
    "rose_ink": "#9A5266",
    "brass": "#B98A3E",
    "brass_ink": "#8A6424",
    "navy": "#1B2B44",
    "ink": "#2E3A44",
    "slate": "#6B7780",
    "slate_2": "#97A1A8",
    "bone": "#F4F1EA",
    "mint": "#EEF5F2",
    "rose_tint": "#F7EEF1",
    "brass_tint": "#F6EFE2",
    "hair": "#DDE7E3",
}

BATCH_CSV_COLUMNS = (
    "filename",
    "status",
    "error_code",
    "error_message",
    "format",
    "sample_rate_hz",
    "duration_s",
    "channels_present",
    "car_applied",
    "original_filter_settings",
    "metadata_mains_hz",
    "detected_mains_hz",
    "applied_notch_hz",
    "simultaneous_clean_epochs",
    "total_epochs",
    "clean_epoch_pct",
    "faa",
    "tar",
    "posterior_alpha",
    "frontal_beta",
    "peak_alpha_hz",
    "warnings_count",
    "warnings_summary",
    "pipeline_version",
)
