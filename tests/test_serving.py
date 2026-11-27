"""API, alerts, volume, and a synthetic forward pass. No dataset download."""

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import torch
import yaml
from fastapi.testclient import TestClient
from PIL import Image

import braintumor.api as api
from braintumor.alerts import send_alert
from braintumor.inference import Predictor, SlicePrediction, render_mask
from braintumor.models import SliceClassifier, UNet
from braintumor.time_saved import estimate_time_saved
from braintumor.volume import is_flagged, slice_volume_ml


def _png(value: int = 40) -> bytes:
    image = Image.fromarray(np.full((32, 32), value, dtype=np.uint8), mode="L")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _prediction(mask: np.ndarray) -> SlicePrediction:
    blank = np.zeros((128, 128), dtype=np.float32)
    heat = np.zeros((128, 128), dtype=np.float32)
    return SlicePrediction(
        mask=mask,
        gradcam=heat,
        gradcam_pp=heat,
        probability=0.8,
        tumor_pixels=int((mask > 0).sum()),
        tumor_fraction=float((mask > 0).mean()),
        class_pixels={"NCR": 0, "ED": int((mask == 2).sum()), "ET": 0},
        inference_seconds=0.01,
        mask_png=render_mask(mask, blank),
        gradcam_overlay_png=render_mask(mask, blank),
    )


class FakePredictor:
    def __init__(self, mask: np.ndarray):
        self.mask = mask
        self.closed = False

    def predict(self, image: np.ndarray) -> SlicePrediction:
        assert image.shape == (4, 128, 128)
        return _prediction(self.mask)

    def close(self) -> None:
        self.closed = True


def test_slice_volume_is_the_parametric_formula():
    assert slice_volume_ml(10, spacing_mm=1.0, thickness_mm=1.0) == 0.01
    assert is_flagged(0.05, 0.05)
    assert not is_flagged(0.049, 0.05)


def test_time_saved_marks_the_radiologist_term_as_unmeasured():
    estimate = estimate_time_saved(
        n_scans=2,
        slices_per_scan=10,
        assumed_radiologist_minutes_per_slice=1.0,
        measured_inference_seconds_per_slice=6.0,
    )
    assert estimate["radiologist_time_was_measured"] is False
    assert estimate["inference_time_was_measured"] is True
    assert estimate["label"].startswith("parametric estimate")
    assert abs(estimate["estimated_minutes_saved"] - 18.0) < 1e-9


def test_alert_log_fallback_and_webhook_and_email(tmp_path, monkeypatch):
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("ALERT_SMTP_HOST", raising=False)
    monkeypatch.delenv("ALERT_EMAIL_TO", raising=False)
    log_path = tmp_path / "alerts.log"
    logged = send_alert({"event": "scan_flagged", "scan_id": "a"}, log_path)
    assert logged["channel"] == "log"
    assert "scan_flagged" in log_path.read_text()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            self.server.body = self.rfile.read(size)
            self.send_response(204)
            self.end_headers()

        def log_message(self, _format, *_args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("ALERT_WEBHOOK_URL", f"http://127.0.0.1:{server.server_address[1]}/hook")
        sent = send_alert({"event": "scan_flagged", "scan_id": "b"}, log_path)
        assert sent["webhook"] == "sent"
        assert sent["channel"] == "webhook"
        assert json.loads(server.body)["scan_id"] == "b"
    finally:
        server.shutdown()

    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "http://127.0.0.1:9/missing")
    failed = send_alert({"event": "scan_flagged", "scan_id": "c"}, log_path)
    assert failed["webhook"] == "failed"
    assert failed["channel"] == "log"
    assert "webhook_failed" in log_path.read_text()

    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.setenv("ALERT_SMTP_HOST", "smtp.test")
    monkeypatch.setenv("ALERT_EMAIL_TO", "reader@example.com")
    sent_messages = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=None):
            self.host = host

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def send_message(self, message):
            sent_messages.append(message)

        def starttls(self):
            return None

        def login(self, _user, _password):
            return None

    monkeypatch.setattr("braintumor.alerts.smtplib.SMTP", FakeSMTP)
    mailed = send_alert({"event": "scan_flagged", "scan_id": "d"}, log_path)
    assert mailed["email"] == "sent"
    assert mailed["channel"] == "email"
    assert sent_messages[0]["To"] == "reader@example.com"


def test_health_and_predict_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("REVIEW_DB", str(tmp_path / "reviews.sqlite"))
    monkeypatch.setenv("ALERT_LOG_PATH", str(tmp_path / "alerts.log"))
    monkeypatch.setenv("FLAG_TUMOR_FRACTION", "0.05")
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("ALERT_SMTP_HOST", raising=False)
    monkeypatch.delenv("ALERT_EMAIL_TO", raising=False)

    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[:40, :40] = 2
    with TestClient(api.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["models_loaded"] is False
        assert "Not for clinical use" in health.json()["not_for_clinical_use"]
        missing = client.post("/predict", files=_files())
        assert missing.status_code == 503

        api._predictor = FakePredictor(mask)
        response = client.post(
            "/predict",
            data={"scan_id": "case-1", "spacing_mm": "1", "thickness_mm": "1"},
            files=_files(),
        )
        assert response.status_code == 200
        body = response.json()
        assert body["flagged"] is True
        assert body["volume_is_parametric"] is True
        assert abs(body["estimated_slice_volume_ml"] - body["tumor_pixels"] / 1000) < 1e-9
        for key in ("mask_png_base64", "gradcam_overlay_png_base64"):
            decoded = base64.b64decode(body[key])
            assert decoded.startswith(b"\x89PNG")
        assert "case-1" in (tmp_path / "alerts.log").read_text()
        rows = api._store.list_rows()
        assert rows[0]["scan_id"] == "case-1"
        assert rows[0]["flagged"] is True


def _files() -> dict:
    payload = _png()
    return {
        "t1": ("t1.png", payload, "image/png"),
        "t1ce": ("t1ce.png", payload, "image/png"),
        "t2": ("t2.png", payload, "image/png"),
        "flair": ("flair.png", payload, "image/png"),
    }


def test_synthetic_forward_pass_shapes():
    torch.manual_seed(0)
    predictor = Predictor(UNet(base=4), SliceClassifier())
    try:
        prediction = predictor.predict(np.zeros((4, 128, 128), dtype=np.float32))
    finally:
        predictor.close()
    assert prediction.mask.shape == (128, 128)
    assert prediction.gradcam.shape == (128, 128)
    assert prediction.gradcam.min() >= -1e-6
    assert prediction.mask_png.startswith(b"\x89PNG")


def test_compose_file_lists_the_services():
    document = yaml.safe_load(open("docker-compose.yml", encoding="utf-8"))
    assert "api" in document["services"]
    assert "dashboard" in document["services"]
    assert "CHECKPOINT_DIR" in document["services"]["api"]["environment"]


def test_recorded_inference_time_is_a_real_timing_file():
    path = "results/inference_time.json"
    document = json.loads(open(path, encoding="utf-8").read())
    assert document["not_for_clinical_use"] is True
    assert document["n_slices"] == 20
    assert document["median_seconds"] > 0
    assert "radiologist" not in document["what_was_timed"].lower()
