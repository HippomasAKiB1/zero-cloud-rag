"""
S0 Calibration Protocols and Hardware Constants.

Frozen pre-registration thresholds for Sprint 0.
"""

# Hardware Sampling & Interval Constraints
SAMPLING_INTERVAL_SEC: float = 0.100  # Exactly 10 Hz (100 ms)
DWM_SAMPLE_SECONDS: float = 30.0  # Duration for idle DWM VRAM baseline sampling

# Thermal & Cooldown Guards
COOLDOWN_SECONDS: int = 180  # Mandatory idle sleep between consecutive runs
ABORT_TEMPERATURE_C: int = 74  # Hardware protection abort threshold for GTX 1650

# Pre-Registration Reproducibility Gates
MAX_ACCEPTABLE_COV_PCT: float = 5.0  # Gate 0: Peak VRAM CoV must be <= 5.0%

# Default Repetition Counts
DEFAULT_RUNS: int = 3
DEFAULT_WARMUP_ITERS: int = 3
DEFAULT_MEASURE_ITERS: int = 5
