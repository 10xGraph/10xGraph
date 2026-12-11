"""
Reporter and simulator configuration models for agent evaluation.

This module defines:
    - UserSimulatorConfig: Configuration for AI-powered user simulation.
    - ReporterConfig: Configuration for evaluation result reporters.
"""

from __future__ import annotations

import warnings
from typing import Self

from pydantic import BaseModel, model_validator


class UserSimulatorConfig(BaseModel):
    """Configuration for AI-powered user simulation.

    Attributes:
        model: Model to use for generating user prompts.
        max_invocations: Maximum number of conversation turns.
        temperature: Temperature for generation; None leaves the model default.
        thinking_enabled: Deprecated, no effect, removed in 2.0.
        thinking_budget: Token budget for thinking (if enabled).
        api_style: OpenAI API style — ``"responses"`` (default) or ``"chat"``
            for models that only support the legacy Chat Completions endpoint.
    """

    model: str = "gemini-2.5-flash"
    max_invocations: int = 10
    temperature: float | None = None
    thinking_enabled: bool = False
    thinking_budget: int = 10240
    api_style: str = "responses"

    @model_validator(mode="after")
    def _warn_unused_fields(self) -> Self:
        if self.thinking_enabled:
            warnings.warn(
                "UserSimulatorConfig.thinking_enabled has no effect and will be removed in 2.0.",
                DeprecationWarning,
                stacklevel=3,
            )
        return self


class ReporterConfig(BaseModel):
    """Configuration for evaluation result reporters.

    Controls which reporters are enabled and where output files
    are written after an evaluation completes.

    Attributes:
        enabled: Master switch — when False, no reporters run automatically.
        output_dir: Directory for generated report files.
        console: Enable console (stdout) reporting.
        json_report: Enable JSON file reporting.
        html: Enable HTML file reporting.
        junit_xml: Enable JUnit XML file reporting.
        verbose: Verbose console output (show all cases, not just failures).
        include_details: Include full criterion details in file reports.
        include_trajectory: Include trajectory data in JSON reports.
        include_node_responses: Include per-node intermediate data in reports.
        include_actual_response: Include agent final response in reports.
        include_tool_call_details: Include tool arguments and results in reports.
        timestamp_files: Append a timestamp and unique run suffix to generated filenames.
    """

    enabled: bool = True
    output_dir: str = "eval_reports"
    console: bool = True
    json_report: bool = True
    html: bool = True
    junit_xml: bool = False
    verbose: bool = True
    include_details: bool = True
    include_trajectory: bool = True
    include_node_responses: bool = True
    include_actual_response: bool = True
    include_tool_call_details: bool = True
    timestamp_files: bool = True
