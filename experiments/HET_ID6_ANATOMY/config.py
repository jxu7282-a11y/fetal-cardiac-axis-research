"""Pre-registered constants for the three anatomy-driven ID6 routes.

No value here is searched or tuned; every constant is fixed before training.
"""

# A. Anatomy-conditioned ID6
ANATOMY_HIDDEN = 16

# B. Multi-scale Global Anatomy
MSGLOBAL_HIDDEN = 32
MSGLOBAL_POOLS = (1, 2, 4, 8)

# C. Region-level Anatomy
REGION_DIM = 32
REGION_K = 8
REGION_LOW_RES = 96
LAMBDA_REGION = 0.1        # fixed auxiliary region-level loss weight

ID6_CLASS_INDEX = 6
