"""Formal single-image IRIS inference; no archived-source imports."""

def analyze_image(*args, **kwargs):
    from .pipeline import analyze_image as run
    return run(*args, **kwargs)


__all__ = ["analyze_image"]
