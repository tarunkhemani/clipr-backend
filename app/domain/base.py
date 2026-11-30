from datetime import datetime, timezone
from fractions import Fraction
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Id = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
ClientId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._:-]{1,128}$")]
# JSON numbers must remain exactly representable by JavaScript consumers.
TimeUs = Annotated[int, Field(strict=True, ge=0, le=9_007_199_254_740_991, description="Integer microseconds; never seconds or milliseconds.")]
PositiveInt = Annotated[int, Field(strict=True, gt=0, le=2_147_483_647)]
UnitFloat = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]


def new_id() -> str:
    return uuid4().hex


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_default=True)


class Versioned(Contract):
    schema_version: Literal[1] = 1


class Rational(Contract):
    numerator: PositiveInt
    denominator: PositiveInt

    def fraction(self) -> Fraction:
        return Fraction(self.numerator, self.denominator)

    def frame_time_us(self, frame: int) -> int:
        """Round each absolute frame boundary once, half up, without drift."""
        if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
            raise ValueError("Frame index must be a nonnegative integer")
        value = frame * 1_000_000 * self.denominator
        return (2 * value + self.numerator) // (2 * self.numerator)


def unique(values, label: str):
    values = list(values)
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate {label}")
