"""Fixed pipeline settings. Changing any value requires a new PIPELINE_VERSION."""

PIPELINE_VERSION = "0.3.0"
RANDOM_STATE = 42
DISCLAIMER = "For research and wellness use. Not a diagnosis. The treating doctor decides."
VALID_CONDITIONS = ("EC", "EO")
VALID_VISITS = ("baseline", "followup")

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

# Step 2: standardise
SFREQ = 250.0
NOTCH_HZ = 50.0
L_FREQ, H_FREQ = 1.0, 40.0

# Step 3: ICA blink removal
ICA_COMPONENTS = 15
ICA_MAX_ITER = 500
EOG_CHANNEL_PAIRS = (("Fp1", "Fp2"), ("AF3", "AF4"))  # first pair present is used
EOG_THRESHOLD = 3.0
POSTERIOR_GUARD_CHANNELS = ("O1", "O2", "Pz")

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
