"""Tabular projection of already evaluated per-gather rows; no metric mathematics."""

import csv


def write_metrics_csv(path, rows, evaluator):
    if not rows:
        return
    comparisons = any("input" in row for row in rows)
    names = evaluator.metric_names
    extra = (
        [f"{prefix}_{name}" for prefix in ("input", "delta") for name in names]
        if comparisons
        else []
    )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_file_id",
                "source_revision",
                "gather_id",
                *evaluator.count_columns,
                *names,
                *extra,
            ],
        )
        writer.writeheader()
        for row in rows:
            values = {
                "source_file_id": row["source_key"]["file_id"],
                "source_revision": row["source_key"]["revision"],
                "gather_id": row["source_key"]["gather_id"],
                **{name: row[name] for name in evaluator.count_columns},
                **row["values"],
            }
            if comparisons:
                values.update(
                    {
                        f"input_{name}": row.get("input", {}).get("values", {}).get(name)
                        for name in names
                    }
                )
                values.update({f"delta_{name}": row.get("delta", {}).get(name) for name in names})
            writer.writerow(values)
