"""Post-hoc calibration fitted on the calibration split only."""
import numpy as np
from scipy.optimize import minimize_scalar

from .metrics import nll_from_logits


def fit_temperature(logits, y, bounds=(0.05, 20.0)) -> float:
    """Temperature scaling (Guo et al., 2017): one scalar T minimising NLL of softmax(z / T)."""
    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    res = minimize_scalar(lambda lt: nll_from_logits(logits, y, np.exp(lt)),
                          bounds=(lo, hi), method="bounded", options={"xatol": 1e-5})
    return float(np.exp(res.x))
