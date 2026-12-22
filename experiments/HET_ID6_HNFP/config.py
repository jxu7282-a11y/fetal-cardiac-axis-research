"""Pre-registered constants for the four parallel ID6 false-positive routes.

No value here is searched or tuned; every constant is fixed before training.
"""
# A. HNBS - hard-negative background suppression
MINING_FRACTION = 0.01      # top 1% of frozen-B2 ID6 probability among GT != 6 px
LAMBDA_HN = 1.0

# B. FPR - region-level positive/negative prototype
PROTOTYPE_DIM = 16
LAMBDA_PROTO = 1.0
PROTO_MARGIN = 0.5
PROTO_EMA = 0.99
PROTO_WARMUP_UPDATES = 50   # prototype loss activates after 50 EMA updates

# C. PNE - pixel-level positive/negative equal contrastive
CONTRAST_DIM = 16
CONTRAST_TAU = 0.1
LAMBDA_CONTRAST = 1.0
CONTRAST_MAX_SAMPLES = 256

ID6_CLASS_INDEX = 6
