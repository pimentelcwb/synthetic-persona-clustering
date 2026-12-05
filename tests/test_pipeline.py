"""Offline integration checks: real clustering, simulated API responses."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import persona_pipeline as pipeline


class PipelineTests(unittest.TestCase):
    def test_shared_api_key_and_explicit_override(self):
        for value in (None, "", "${OPENAI_API_KEY}", "separate-test-key"):
            settings = {"OPENAI_API_KEY": "shared-test-key"}
            if value is not None:
                settings["CHAT_API_KEY"] = value
            with self.subTest(value=value), patch.dict(os.environ, settings, clear=True):
                self.assertEqual(pipeline.api_key("CHAT_API_KEY"),
                                 "separate-test-key" if value == "separate-test-key"
                                 else "shared-test-key")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "nested" / "personas.json"
        settings = {
            "INPUT_JSON": pipeline.PROJECT_ROOT / "docs/sample_input.json",
            "OUTPUT_JSON": self.output,
            "FORCE_K": None,
            "K_MIN": 2,
            "K_MAX": 5,
            "EMBED_BATCH_SIZE": 32,
        }
        for prefix in ("EMBEDDING", "CHAT"):
            settings.update({
                prefix + "_ENDPOINT": "https://offline.invalid/v1",
                prefix + "_API_KEY": "offline-test-key",
                prefix + "_DEPLOYMENT": "offline-test-model",
            })
        fixture = self.root / "fixture.json"
        fixture.write_text(json.dumps({"rows": [
            {"id": str(i), "usage_frequency": "Daily"} for i in range(1, 7)
        ]}), encoding="utf-8")
        settings["INPUT_JSON"] = fixture
        config = patch.multiple(pipeline, **settings)
        config.start()
        self.addCleanup(config.stop)
        factory = patch.object(pipeline, "OpenAI")
        self.client_factory = factory.start()
        self.addCleanup(factory.stop)
        # Prevent accidental network calls even if the client implementation changes.
        network = patch("socket.socket.connect", side_effect=AssertionError("Network forbidden"))
        network.start()
        self.addCleanup(network.stop)
        self.client = self.client_factory.return_value

    def input_rows(self, rows):
        path = self.root / "input.json"
        path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
        pipeline.INPUT_JSON = path

    def test_full_pipeline_with_real_clustering(self):
        # Three deliberately separated pairs, in the test fixture's record order.
        vectors = [[0, 0], [10, 0], [0, 10], [0.1, 10], [0.1, 0], [10.1, 0]]
        self.client.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(index=i, embedding=v) for i, v in enumerate(vectors)]
        )

        def complete(**kwargs):
            payload = json.loads(kwargs["messages"][1]["content"])
            persona = payload["schema"]
            persona.update(
                title="Simulated persona",
                summary="Offline test fixture; not an analytical result.",
                representative_ids=[row["id"] for row in payload["records"]],
            )
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(persona))
            )])

        self.client.chat.completions.create.side_effect = complete
        pipeline.main()
        output = json.loads(self.output.read_text())
        self.assertEqual(output["total_records"], 6)
        self.assertEqual(output["clusters"], 3)
        self.assertEqual(len(output["personas"]), 3)
        self.assertEqual(sum(c["cluster_size"] for c in output["personas"]), 6)
        groups = {frozenset(c["persona"]["representative_ids"]) for c in output["personas"]}
        self.assertEqual(groups, {frozenset(pair) for pair in [("1", "5"), ("2", "6"), ("3", "4")]})
        self.assertEqual(self.client.chat.completions.create.call_count, 3)
        self.assertEqual(output["metadata"]["records_per_persona"], "all")
        self.assertGreater(output["clustering"]["silhouette_score"], 0.9)
        self.assertEqual([row["k"] for row in output["clustering"]["scores_by_k"]], [2, 3, 4, 5])
        self.assertEqual(sorted(i for c in output["personas"] for i in c["record_indices"]), list(range(6)))
        html = self.output.with_suffix(".html").read_text()
        self.assertIn('id="methodology"', html)
        self.assertIn('Simulated persona', html)

    def test_all_records_and_fields_are_sent(self):
        rows = [{"id": str(i), **{f"field_{j}": ["original", j] for j in range(85)}}
                for i in range(25)]
        def complete(**kwargs):
            payload = json.loads(kwargs["messages"][1]["content"])
            self.assertEqual(payload["records"], rows)
            persona = payload["schema"]
            persona.update(title="Full cluster", summary="All records", representative_ids=["24"])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(persona)))])
        self.client.chat.completions.create.side_effect = complete
        self.assertEqual(pipeline.synthesize_persona(0, rows)["representative_ids"], ["24"])

    def test_persona_validation_rejects_invalid_structure_and_ids(self):
        valid = {field: [] for field in pipeline.PERSONA_LIST_FIELDS}
        valid.update(persona_id="persona_0", title="Title", summary="Summary", representative_ids=["1"])
        rows = [{"id": "1"}]
        self.assertEqual(pipeline.validate_persona(valid, 0, rows), valid)
        invalid = [[], None, {**valid, "title": ""}, {**valid, "needs": "text"},
                   {**valid, "needs": [{}]}, {**valid, "persona_id": "persona_1"},
                   {**valid, "representative_ids": ["other"]},
                   {**valid, "representative_ids": ["1", "1"]},
                   {**valid, "representative_ids": []},
                   {k: v for k, v in valid.items() if k != "summary"}]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                pipeline.validate_persona(value, 0, rows)

    def test_report_escapes_model_content(self):
        from src.persona_report import render_report
        html = render_report({"total_records": 1, "personas": [{
            "cluster_id": 0, "cluster_size": 1,
            "persona": {"title": '<script>alert("x")</script>', "summary": "A & B",
                        "needs": ['<img src=x onerror=alert(1)>']},
        }]})
        self.assertNotIn('<script>alert', html)
        self.assertNotIn('<img src=x', html)
        self.assertIn('&lt;script&gt;', html)
        self.assertIn('A &amp; B', html)

    def test_bad_inputs_fail_before_client_creation(self):
        for rows in ([], [{}], ["invalid", "rows"], [{"id": "1"}]):
            with self.subTest(rows=rows):
                self.input_rows(rows)
                with self.assertRaises(ValueError):
                    pipeline.main()
                self.client_factory.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_invalid_configuration_fails_before_client_creation(self):
        for settings in ({"FORCE_K": 10}, {"EMBED_BATCH_SIZE": 0},
                         {"K_MIN": 9},
                         {"CHAT_API_KEY": "your_api_key"},
                         {"CHAT_API_KEY": "${MISSING_KEY}"}):
            with self.subTest(settings=settings), patch.multiple(pipeline, **settings):
                with self.assertRaises(ValueError):
                    pipeline.main()
                self.client_factory.assert_not_called()

    def test_input_cannot_be_overwritten(self):
        self.input_rows([{"id": "1"}, {"id": "2"}])
        before = pipeline.INPUT_JSON.read_bytes()
        with patch.object(pipeline, "OUTPUT_JSON", pipeline.INPUT_JSON):
            with self.assertRaisesRegex(ValueError, "paths must be different"):
                pipeline.main()
        self.assertEqual(pipeline.INPUT_JSON.read_bytes(), before)
        self.client_factory.assert_not_called()

    def test_embedding_batches_preserve_records(self):
        def embed(**kwargs):
            return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[float(text), 0])
                                         for i, text in enumerate(kwargs["input"])])
        self.client.embeddings.create.side_effect = embed
        result = pipeline.embed_texts(["1", "2", "3", "4", "5"], batch_size=2)
        self.assertEqual(result[:, 0].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual([len(call.kwargs["input"]) for call in
                          self.client.embeddings.create.call_args_list], [2, 2, 1])


if __name__ == "__main__":
    unittest.main()
