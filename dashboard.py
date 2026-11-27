"""Review list for slices the API or the Gradio demo has already run."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import streamlit as st

from braintumor.constants import NOT_FOR_CLINICAL_USE
from braintumor.service import default_paths
from braintumor.time_saved import estimate_time_saved

st.set_page_config(page_title="MRI review demo", layout="wide")
st.warning(NOT_FOR_CLINICAL_USE)

database, _log = default_paths()
st.title("Slice review queue")
st.caption(
    "Rows appear after `/predict` or the Gradio demo. "
    "Tumor volume is a parametric conversion of the pixels on that one slice."
)

if not database.is_file():
    st.info(f"No review database at {database} yet. Run a prediction first.")
    rows = []
else:
    from braintumor.review_store import ReviewStore

    store = ReviewStore(database)
    rows = store.list_rows(limit=500)
    store.close()

flagged = [row for row in rows if row["flagged"]]
col1, col2, col3 = st.columns(3)
col1.metric("Slices processed", int(len(rows)))
col2.metric("Flagged for review", int(len(flagged)))
if rows:
    median_ml = statistics.median(row["estimated_slice_volume_ml"] for row in rows)
    col3.metric("Median slice volume (ml, parametric)", f"{median_ml:.4f}")
else:
    col3.metric("Median slice volume (ml, parametric)", "n/a")

only_flagged = st.checkbox("Show flagged rows only", value=False)
shown = flagged if only_flagged else rows
columns = [
    "id",
    "created_at",
    "scan_id",
    "tumor_pixels",
    "tumor_fraction",
    "estimated_slice_volume_ml",
    "spacing_mm",
    "thickness_mm",
    "probability",
    "flagged",
    "inference_seconds",
]
if shown:
    st.dataframe([{key: row[key] for key in columns} for row in shown], use_container_width=True, hide_index=True)
else:
    st.write("Nothing in this view yet.")

st.header("Parametric estimate of time saved")
st.info(
    "Only the model inference time below was measured, on this project's CPU, "
    "for one 128×128 slice. The radiologist minutes are an assumption you type. "
    "This is not a time-and-motion study and not a clinical claim."
)

time_path = Path("results/inference_time.json")
measured = None
if time_path.is_file():
    measured_doc = json.loads(time_path.read_text())
    measured = float(measured_doc["median_seconds"])
    st.write(
        f"Measured median end-to-end inference: **{measured:.4f} s/slice** "
        f"({measured_doc['n_slices']} slices, {measured_doc['device']}, "
        f"{measured_doc.get('threads', '?')} threads). See `results/inference_time.json`."
    )
else:
    st.error("results/inference_time.json is missing, so this page will not invent a runtime.")

n_scans = st.number_input("Number of scans (your input)", min_value=0, value=0, step=1)
slices_per = st.number_input("Slices per scan (your input)", min_value=0.0, value=0.0, step=1.0)
assumed = st.number_input(
    "Assumed radiologist minutes per slice (your input, not measured here)",
    min_value=0.0,
    value=0.0,
    step=0.1,
    help="Leave this as a number you are willing to assume. Do not treat the default 0 as data.",
)
if measured is None:
    st.stop()
if st.button("Compute the parametric estimate"):
    estimate = estimate_time_saved(
        n_scans=int(n_scans),
        slices_per_scan=float(slices_per),
        assumed_radiologist_minutes_per_slice=float(assumed),
        measured_inference_seconds_per_slice=measured,
    )
    st.json(estimate)
    st.caption(estimate["label"] + ". " + NOT_FOR_CLINICAL_USE)
