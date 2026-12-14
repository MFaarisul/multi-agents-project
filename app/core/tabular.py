import re
from dataclasses import dataclass

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@dataclass
class Columns:
    numeric: list[str]
    time: str | None
    categorical: list[str]

    @property
    def label(self) -> str | None:
        return self.time or (self.categorical[0] if self.categorical else None)


def classify_columns(rows: list[dict]) -> Columns:
    """Split result columns into numeric, time-like (ISO dates) and categorical."""
    if not rows:
        return Columns([], None, [])
    columns = list(rows[0].keys())
    numeric = [
        c for c in columns
        if any(is_number(r.get(c)) for r in rows)
        and all(is_number(r.get(c)) or r.get(c) is None for r in rows)
    ]
    rest = [c for c in columns if c not in numeric]
    time = next(
        (c for c in rest if all(_ISO_DATE.match(str(r.get(c) or "")) for r in rows)), None
    )
    return Columns(numeric, time, [c for c in rest if c != time])
