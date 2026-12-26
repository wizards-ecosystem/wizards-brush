from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.model_sources import revision_for
from backend.app.routers import system


class CatalogSnapshotReadiness(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(type(settings), "hf_hub_path", property(lambda _: self.cache)))
        self.enterContext(patch.object(system, "remote_gpu_health", new_callable=AsyncMock))
        self.enterContext(patch("backend.app.engine.identify._index_path", return_value=None))
        app = FastAPI()
        app.include_router(system.router, prefix="/api")
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def write(self, name, rev, path):
        file = self.cache / ("models--" + name.replace("/", "--")) / "snapshots" / rev / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"{}" if path.endswith(".json") else b"test weight")

    def catalog(self, model):
        with patch.object(settings, "local_image_model", model):
            response = self.client.get("/api/backends")
        self.assertEqual(response.status_code, 200)
        local = next(b for b in response.json()["backends"] if b["id"] == "local")
        row = next(m for m in local["models"] if m["id"] == model)
        return row["status"], row["ready"]

    def test_split_revisions_do_not_count_as_one_cached_model(self):
        name = "example/custom-model"
        self.write(name, "a", "model_index.json")
        self.write(name, "b", "transformer/model.safetensors")
        self.assertEqual(self.catalog(name), ("partial", False))
        self.write(name, "a", "transformer/model.safetensors")
        self.assertEqual(self.catalog(name), ("ready", True))

    def test_custom_slot_honors_local_main_reference(self):
        name = "example/custom-model"
        self.write(name, "old", "config.json")
        self.write(name, "old", "model.bin")
        ref = self.cache / "models--example--custom-model" / "refs" / "main"
        ref.parent.mkdir()
        ref.write_text("current")
        self.assertEqual(self.catalog(name), ("partial", False))
        self.write(name, "current", "config.json")
        self.write(name, "current", "model.bin")
        self.assertEqual(self.catalog(name), ("ready", True))

    def test_complete_old_copy_does_not_satisfy_a_pinned_model(self):
        name = "Tongyi-MAI/Z-Image-Turbo"
        pin = revision_for(name)
        self.assertIsNotNone(pin)
        self.write(name, "older", "model_index.json")
        self.write(name, "older", "transformer/model.safetensors")
        self.assertEqual(self.catalog(name), ("partial", False))
        self.write(name, pin, "model_index.json")
        self.assertEqual(self.catalog(name), ("partial", False))
        self.write(name, pin, "transformer/model.safetensors")
        self.assertEqual(self.catalog(name), ("ready", True))
