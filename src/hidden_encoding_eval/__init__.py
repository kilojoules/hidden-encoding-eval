"""Hidden Encoding Eval: blind mechanistic interpretability benchmark."""

from .models import MLPClassifier, ModelConfig
from .grader import grade_trial, GradingResult

__all__ = ["MLPClassifier", "ModelConfig", "grade_trial", "GradingResult"]
