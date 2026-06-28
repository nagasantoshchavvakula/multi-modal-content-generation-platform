"""
Test Suite — Module 4: Platform Integration
============================================
Run: pytest tests/test_platform.py -v

These tests use FastAPI's TestClient (no running server needed).
They also do lightweight import/structure checks on the Streamlit app.

HOW TO PASS:
    Implement every endpoint and function marked # TODO in:
        src/platform/api.py
        src/platform/app.py
"""

import pytest
import base64
import importlib

# ---------------------------------------------------------------------------
# FastAPI tests
# ---------------------------------------------------------------------------

# We import TestClient inside the test class so the import error is
# reported as a test failure rather than a collection error.

class TestHealthEndpoint:
    def test_health_returns_200(self):
        """GET /health must return HTTP 200."""
        from fastapi.testclient import TestClient
        from src.platform.api import app
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}. "
            "Implement the /health endpoint to return {'status': 'ok'}."
        )

    def test_health_body(self):
        """GET /health response body must contain {'status': 'ok'}."""
        from fastapi.testclient import TestClient
        from src.platform.api import app
        client = TestClient(app)
        data = client.get("/health").json()
        assert data.get("status") == "ok", (
            f"Expected {{'status': 'ok'}}, got {data}."
        )


class TestImageEndpoint:
    @pytest.fixture(scope="class")
    def client(self):
        from fastapi.testclient import TestClient
        from src.platform.api import app
        return TestClient(app)

    def test_generate_image_status_200(self, client):
        """POST /generate/image must return HTTP 200."""
        resp = client.post("/generate/image", json={"noise_scale": 0.1})
        assert resp.status_code == 200, (
            f"Expected 200, got {resp.status_code}: {resp.text}"
        )

    def test_generate_image_has_required_fields(self, client):
        """Response must contain 'image_base64' and 'message'."""
        resp = client.post("/generate/image", json={"noise_scale": 0.1})
        data = resp.json()
        assert "image_base64" in data, "Missing field 'image_base64' in response."
        assert "message" in data, "Missing field 'message' in response."

    def test_generate_image_valid_base64(self, client):
        """'image_base64' must be a valid base64-encoded string."""
        resp = client.post("/generate/image", json={"noise_scale": 0.1})
        b64 = resp.json().get("image_base64", "")
        try:
            decoded = base64.b64decode(b64)
            assert len(decoded) > 0
        except Exception as e:
            pytest.fail(f"image_base64 is not valid base64: {e}")

    def test_generate_image_is_png(self, client):
        """Decoded image bytes must start with the PNG magic bytes."""
        resp = client.post("/generate/image", json={"noise_scale": 0.1})
        b64 = resp.json().get("image_base64", "")
        decoded = base64.b64decode(b64)
        png_magic = b"\x89PNG"
        assert decoded[:4] == png_magic, (
            "The generated image is not a valid PNG. "
            "Make sure you save the image with PIL and encode as PNG."
        )

    def test_generate_image_with_seed(self, client):
        """Seeded generation must be deterministic (same seed = same image)."""
        payload = {"noise_scale": 0.2, "latent_seed": 42}
        r1 = client.post("/generate/image", json=payload).json()["image_base64"]
        r2 = client.post("/generate/image", json=payload).json()["image_base64"]
        assert r1 == r2, (
            "Seeded generation returned different images on two identical requests. "
            "Use torch.manual_seed(latent_seed) before sampling the latent vector."
        )


class TestTextEndpoint:
    @pytest.fixture(scope="class")
    def client(self):
        from fastapi.testclient import TestClient
        from src.platform.api import app
        return TestClient(app)

    def test_char_rnn_returns_200(self, client):
        """POST /generate/text with model_type='char_rnn' must return 200."""
        payload = {"prompt": "The product", "max_length": 50, "model_type": "char_rnn"}
        resp = client.post("/generate/text", json=payload)
        assert resp.status_code == 200, f"Got {resp.status_code}: {resp.text}"

    def test_word_lstm_returns_200(self, client):
        """POST /generate/text with model_type='word_lstm' must return 200."""
        payload = {"prompt": "The product", "max_length": 30, "model_type": "word_lstm"}
        resp = client.post("/generate/text", json=payload)
        assert resp.status_code == 200, f"Got {resp.status_code}: {resp.text}"

    def test_invalid_model_type_returns_400(self, client):
        """An unknown model_type must return HTTP 400."""
        payload = {"prompt": "hello", "model_type": "unknown_model"}
        resp = client.post("/generate/text", json=payload)
        assert resp.status_code == 400, (
            f"Expected 400 for unknown model_type, got {resp.status_code}. "
            "Raise HTTPException(status_code=400) for invalid model_type values."
        )

    def test_generated_text_is_nonempty(self, client):
        """'generated_text' field must be a non-empty string."""
        payload = {"prompt": "Red shoes", "max_length": 40, "model_type": "char_rnn"}
        data = client.post("/generate/text", json=payload).json()
        assert isinstance(data.get("generated_text"), str) and len(data["generated_text"]) > 0


class TestContentEndpoint:
    @pytest.fixture(scope="class")
    def client(self):
        from fastapi.testclient import TestClient
        from src.platform.api import app
        return TestClient(app)

    @pytest.mark.parametrize("task", ["generate", "summarize", "classify"])
    def test_valid_tasks_return_200(self, client, task):
        """All valid task types must return HTTP 200."""
        payload = {"prompt": "This is a great product.", "task": task, "max_tokens": 30}
        resp = client.post("/generate/content", json=payload)
        assert resp.status_code == 200, f"Task '{task}' returned {resp.status_code}: {resp.text}"

    def test_few_shot_task_returns_200(self, client):
        """'few_shot' task with examples must return HTTP 200."""
        payload = {
            "prompt": "wireless headphones",
            "task": "few_shot",
            "max_tokens": 30,
            "examples": [
                ["red shoes", "Comfortable red shoes for everyday wear."],
                ["blue bottle", "Durable blue bottle for outdoor adventures."],
            ],
        }
        resp = client.post("/generate/content", json=payload)
        assert resp.status_code == 200, f"Got {resp.status_code}: {resp.text}"

    def test_invalid_task_returns_400(self, client):
        """An unknown task must return HTTP 400."""
        payload = {"prompt": "hello", "task": "make_tea"}
        resp = client.post("/generate/content", json=payload)
        assert resp.status_code == 400, (
            f"Expected 400 for unknown task, got {resp.status_code}."
        )

    @pytest.mark.parametrize("task", ["generate", "summarize", "classify"])
    def test_output_is_nonempty(self, client, task):
        """'output' field must be a non-empty string for all valid tasks."""
        payload = {"prompt": "Amazing quality product.", "task": task, "max_tokens": 30}
        data = client.post("/generate/content", json=payload).json()
        assert isinstance(data.get("output"), str) and len(data["output"]) > 0, (
            f"Task '{task}' returned empty output: {data}"
        )


# ---------------------------------------------------------------------------
# Streamlit app structure tests (import-level, no browser required)
# ---------------------------------------------------------------------------

class TestStreamlitApp:
    @pytest.fixture(scope="class")
    def app_module(self):
        """Import the Streamlit app module. set_page_config is mocked."""
        import unittest.mock as mock
        with mock.patch("streamlit.set_page_config"):
            import src.platform.app as app_mod
            return app_mod

    def test_show_cnn_generator_exists(self, app_module):
        """show_cnn_generator function must exist in app.py."""
        assert hasattr(app_module, "show_cnn_generator") and callable(
            app_module.show_cnn_generator
        ), "Function 'show_cnn_generator' not found in src/platform/app.py."

    def test_show_rnn_generator_exists(self, app_module):
        """show_rnn_generator function must exist in app.py."""
        assert hasattr(app_module, "show_rnn_generator") and callable(
            app_module.show_rnn_generator
        ), "Function 'show_rnn_generator' not found in src/platform/app.py."

    def test_show_transformer_generator_exists(self, app_module):
        """show_transformer_generator function must exist in app.py."""
        assert hasattr(app_module, "show_transformer_generator") and callable(
            app_module.show_transformer_generator
        ), "Function 'show_transformer_generator' not found in src/platform/app.py."

    def test_main_function_exists(self, app_module):
        """main() function must exist in app.py."""
        assert hasattr(app_module, "main") and callable(app_module.main), (
            "Function 'main' not found in src/platform/app.py."
        )

    def test_api_base_is_defined(self, app_module):
        """API_BASE constant must be defined."""
        assert hasattr(app_module, "API_BASE"), (
            "Constant 'API_BASE' not found in src/platform/app.py. "
            "Define it as the FastAPI server URL, e.g. 'http://localhost:8000'."
        )
