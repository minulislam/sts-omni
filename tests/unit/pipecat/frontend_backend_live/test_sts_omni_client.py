# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107

"""The same-origin STS Omni browser client mount."""

import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from nemotron_voice_agent.pipecat.runtime.server import _mount_sts_omni_client


class ClientMountTests(unittest.TestCase):
    def test_only_the_explicit_client_assets_are_served(self):
        app = FastAPI()
        with patch.dict(os.environ, {"STS_OMNI_CLIENT": "true"}):
            _mount_sts_omni_client(app)
        client = TestClient(app)
        page = client.get("/sts-omni")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Hold to talk", page.text)
        self.assertIn("Stop speaking", page.text)
        self.assertEqual(client.get("/sts-omni/app.js").status_code, 200)
        self.assertEqual(client.get("/sts-omni/style.css").status_code, 200)
        self.assertEqual(client.get("/sts-omni/../pyproject.toml").status_code, 404)

    def test_the_client_is_not_mounted_without_the_explicit_switch(self):
        app = FastAPI()
        with patch.dict(os.environ, {"STS_OMNI_CLIENT": "false"}):
            _mount_sts_omni_client(app)
        self.assertEqual(TestClient(app).get("/sts-omni").status_code, 404)


if __name__ == "__main__":
    unittest.main()
