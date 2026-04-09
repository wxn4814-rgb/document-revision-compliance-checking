from __future__ import annotations

from abc import ABC
from typing import List

from .schemas import ComplianceResult

try:
    from models import RequestUnit
except Exception:  # pragma: no cover
    from ..models import RequestUnit  # type: ignore


class BaseComplianceCalibrator(ABC):
    """
    可插拔的语义校准接口。

    默认不调用任何模型。后续若接入 LLM，建议只用于：
    1. 边界 case 的 fully / partially / not_checkable 细调；
    2. rationale 改写；
    3. 低可验证 request 的不确定性解释。
    """

    def calibrate(self, request_unit: RequestUnit, result: ComplianceResult) -> ComplianceResult:
        return result


class NullComplianceCalibrator(BaseComplianceCalibrator):
    pass
