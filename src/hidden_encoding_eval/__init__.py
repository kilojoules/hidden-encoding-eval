"""Hidden Encoding Eval v0.2: blind mechanistic interpretability benchmark."""

from .models import MLPClassifier, ModelConfig
from .grader import grade_trial, summarize_suite_results, GradingResult

__all__ = ["MLPClassifier", "ModelConfig", "grade_trial", "summarize_suite_results", "GradingResult"]
