import sys
import warnings

if sys.platform != "linux":
    warnings.warn(
        f"DriftTTS is built for Linux. Things may break on {sys.platform}, "
        "use at your own risk.",
        stacklevel=2,
    )
