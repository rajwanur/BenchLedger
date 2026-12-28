"""Decision engine, download manifest builder, and Markdown report renderer."""

from modelinfo.reporting.analyzer import DifferenceExplanation, ModelVerdict, analyze_model
from modelinfo.reporting.manifest import DownloadManifest, build_manifest
from modelinfo.reporting.markdown import render_comparison_report, render_model_report, save_report

__all__ = [
    "DifferenceExplanation",
    "DownloadManifest",
    "ModelVerdict",
    "analyze_model",
    "build_manifest",
    "render_comparison_report",
    "render_model_report",
    "save_report",
]
