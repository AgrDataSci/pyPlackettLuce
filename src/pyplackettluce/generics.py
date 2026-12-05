"""R-style generic functions, so R code translates line by line.

``coef(mod)`` calls ``mod.coef()``, ``summary(mod)`` calls
``mod.summary()`` and so on, as S3 dispatch does in R.
"""
from __future__ import annotations

import numpy as np

from .qvcalc import qvcalc_default

__all__ = ["coef", "vcov", "summary", "logLik", "deviance", "AIC", "BIC", "itempar",
           "qvcalc", "fitted", "simulate", "estfun", "predict", "nobs", "anova"]


def _dispatch(name, obj, *args, **kwargs):
    fun = getattr(obj, name, None)
    if fun is None:
        raise TypeError(f"no method `{name}` for an object of class {type(obj).__name__}")
    return fun(*args, **kwargs)


def coef(object, *args, **kwargs):
    """Model coefficients (``coef``)."""
    return _dispatch("coef", object, *args, **kwargs)


def vcov(object, *args, **kwargs):
    """Covariance matrix of the coefficients (``vcov``)."""
    return _dispatch("vcov", object, *args, **kwargs)


def summary(object, *args, **kwargs):
    """Model summary (``summary``)."""
    return _dispatch("summary", object, *args, **kwargs)


def logLik(object, *args, **kwargs):
    """Log-likelihood with degrees of freedom (``logLik``)."""
    return _dispatch("logLik", object, *args, **kwargs)


def deviance(object, *args, **kwargs):
    """Deviance, minus twice the log-likelihood (``deviance``)."""
    return _dispatch("deviance", object, *args, **kwargs)


def AIC(object, *args, **kwargs):
    """Akaike information criterion (``AIC``)."""
    return _dispatch("AIC", object, *args, **kwargs)


def BIC(object, *args, **kwargs):
    """Bayesian information criterion (``BIC``)."""
    return _dispatch("BIC", object, *args, **kwargs)


def itempar(object, *args, **kwargs):
    """Item parameters (``psychotools::itempar``)."""
    return _dispatch("itempar", object, *args, **kwargs)


def qvcalc(object, *args, **kwargs):
    """Quasi-variances (``qvcalc``) of a model or of a covariance matrix."""
    if hasattr(object, "qvcalc"):
        return object.qvcalc(*args, **kwargs)
    return qvcalc_default(object, *args, **kwargs)


def fitted(object, *args, **kwargs):
    """Fitted probabilities (``fitted``)."""
    return _dispatch("fitted", object, *args, **kwargs)


def simulate(object, *args, **kwargs):
    """Simulate from a fitted model (``simulate``)."""
    return _dispatch("simulate", object, *args, **kwargs)


def estfun(object, *args, **kwargs):
    """Score contributions per observation (``sandwich::estfun``)."""
    return _dispatch("estfun", object, *args, **kwargs)


def predict(object, *args, **kwargs):
    """Predictions (``predict``)."""
    return _dispatch("predict", object, *args, **kwargs)


def nobs(object, *args, **kwargs):
    """Number of observations (``nobs``)."""
    return _dispatch("nobs", object, *args, **kwargs)


def anova(object, *args, **kwargs):
    """Analysis of deviance (``anova``)."""
    return _dispatch("anova", object, *args, **kwargs)
