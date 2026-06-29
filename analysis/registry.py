"""Small registry for analysis operations.

Each analysis receives a mutable workflow context and adds its figures, tables,
metrics, or artifacts there.  This keeps the public output structure stable
while making each analysis independently registerable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, MutableMapping, Sequence


AnalysisRunner = Callable[[MutableMapping[str, object]], None]


@dataclass(frozen=True, slots=True)
class AnalysisDefinition:
    analysis_id: str
    label: str
    run: AnalysisRunner
    required_inputs: tuple[str, ...] = field(default_factory=tuple)


class AnalysisRegistry:
    def __init__(self, analyses: Sequence[AnalysisDefinition] | None = None):
        self._analyses: dict[str, AnalysisDefinition] = {}
        for analysis in analyses or ():
            self.register(analysis)

    def register(self, analysis: AnalysisDefinition) -> AnalysisDefinition:
        if analysis.analysis_id in self._analyses:
            raise ValueError(f"Analysis already registered: {analysis.analysis_id}")
        self._analyses[analysis.analysis_id] = analysis
        return analysis

    def get(self, analysis_id: str) -> AnalysisDefinition:
        return self._analyses[analysis_id]

    def selected(self, selected_ids: Sequence[str]) -> list[AnalysisDefinition]:
        return [self._analyses[analysis_id] for analysis_id in selected_ids if analysis_id in self._analyses]

    def labels(self) -> Mapping[str, str]:
        return {analysis_id: analysis.label for analysis_id, analysis in self._analyses.items()}

    def ids(self) -> list[str]:
        return list(self._analyses.keys())


__all__ = [
    "AnalysisDefinition",
    "AnalysisRegistry",
]
