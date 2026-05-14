from __future__ import annotations

from csv import DictReader, DictWriter
from pathlib import Path
from typing import Any, Iterable


class DataFrame:
    def __init__(self, data: Any = None, schema: Iterable[str] | None = None):
        self._rows: list[dict[str, Any]] = []
        self._columns: list[str] = []

        if data is None:
            if schema is not None:
                self._columns = list(schema)
            return

        if isinstance(data, dict):
            self._columns = list(data.keys())
            values = list(data.values())
            row_count = max((len(v) for v in values), default=0)
            for i in range(row_count):
                row = {}
                for key, col in data.items():
                    row[key] = col[i] if i < len(col) else None
                self._rows.append(row)
            return

        if schema is not None:
            self._columns = list(schema)
            for row in data:
                self._rows.append({col: value for col, value in zip(self._columns, row)})
            return

        if data and isinstance(data, list) and isinstance(data[0], dict):
            self._columns = list(data[0].keys())
            self._rows = [dict(row) for row in data]
            return

        raise TypeError("Unsupported DataFrame input for local polars shim")

    def to_dict(self, as_series: bool = False):
        if as_series:
            return {key: [row.get(key) for row in self._rows] for key in self._columns}
        return {key: [row.get(key) for row in self._rows] for key in self._columns}

    def __getitem__(self, key: str):
        return [row.get(key) for row in self._rows]

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def columns(self) -> list[str]:
        return list(self._columns)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self._rows), len(self._columns))

    def write_csv(self, file: str | Path | None = None):
        if not self._columns and self._rows:
            self._columns = list(self._rows[0].keys())

        if file is None:
            from io import StringIO

            buffer = StringIO()
            writer = DictWriter(buffer, fieldnames=self._columns)
            writer.writeheader()
            writer.writerows(self._rows)
            return buffer.getvalue()

        path = Path(file)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = DictWriter(f, fieldnames=self._columns)
            writer.writeheader()
            writer.writerows(self._rows)
        return None


def read_csv(file: str | Path, infer_schema_length: int | None = None):
    path = Path(file)
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = DictReader(f)
        rows = list(reader)

    if not rows:
        return DataFrame({})

    columns = reader.fieldnames or list(rows[0].keys())
    normalized = {column: [row.get(column) for row in rows] for column in columns}
    return DataFrame(normalized)
