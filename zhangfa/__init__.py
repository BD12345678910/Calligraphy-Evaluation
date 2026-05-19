"""Composition (章法) scoring and word detection utilities.

This module produces a single 章法 score from an image of a multi-character
calligraphy piece. It also exposes `detect_words` which returns per-character
bounding boxes — used both by the scorer and by the combined pipeline.
"""
from .word_detection import detect_words, WordBox
from .zhangfa_score import zhangfa_score, ZhangfaResult

__all__ = ["detect_words", "WordBox", "zhangfa_score", "ZhangfaResult"]
