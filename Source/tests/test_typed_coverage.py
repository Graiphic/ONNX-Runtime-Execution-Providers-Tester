import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto, helper

from nested_fixtures import build_case
from precision_fixtures import container_case, precision_case
from typed_coverage import execute, needs_typed_binding, run
from typed_fixtures import encode_value, exercised_types, fixture_record
from utils import FixtureUnavailable, OpTest, configure_opset, default_model_builder


class GeneratorTests(unittest.TestCase):
    def test_fixed_standard_fixtures_check_at_the_correct_model_opset(self):
        configure_opset(28)
        for name, arity in (("Attention", 3), ("RMSNormalization", 2), ("RotaryEmbedding", 4)):
            with self.subTest(name=name):
                model = OpTest(name).generate_model()
                self.assertEqual(len(model.graph.node[0].input), arity)
                self.assertEqual(model.opset_import[0].version, 28)
                onnx.checker.check_model(model, full_check=True)
        with self.assertRaises(FixtureUnavailable):
            default_model_builder("Attention")

    def test_legacy_dequantize_does_not_emit_block_size(self):
        configure_opset(20)
        model = OpTest("DequantizeLinear").generate_model()
        self.assertNotIn("block_size", [a.name for a in model.graph.node[0].attribute])
        onnx.checker.check_model(model, full_check=True)

    def test_contrib_registration_and_model_seed(self):
        configure_opset(28)
        decoder = OpTest("com.microsoft.DecoderMaskedSelfAttention").generate_model()
        self.assertEqual(decoder.graph.node[0].op_type, "DecoderMaskedSelfAttention")
        self.assertEqual(decoder.graph.node[0].domain, "com.microsoft")
        self.assertEqual(len(decoder.graph.node[0].output), 2)
        tester = OpTest("com.microsoft.QOrderedLongformerAttention")
        first = tester.generate_model().SerializeToString()
        np.random.rand(100)
        self.assertEqual(first, tester.generate_model().SerializeToString())


class TypedFixtureTests(unittest.TestCase):
    def test_archived_microsoft_fixture_uses_and_records_independent_reference(self):
        value = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])
        output = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])
        model = helper.make_model(helper.make_graph([helper.make_node("Gelu", ["x"], ["y"], domain="com.microsoft")],
                                  "gelu", [value], [output]), opset_imports=[helper.make_opsetid("", 28),
                                  helper.make_opsetid("com.microsoft", 1)], ir_version=10)
        import base64

        record = {"id": "Gelu:archived", "operator": "com.microsoft.Gelu", "schema_since_version": 1,
                  "model": base64.b64encode(model.SerializeToString()).decode(), "types": [["T", "tensor(float)"]],
                  "expected": None, "oracle": "No archived reference", "inputs": {"x": encode_value(np.array([-1, 1], dtype=np.float32))}}
        with TemporaryDirectory() as temp:
            manifest = Path(temp)
            (manifest / "inventory.json").write_text('{"model_opset":28,"fixture_count":1}', encoding="utf-8")
            (manifest / "fixtures.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            run(manifest, manifest / "out", "CPUExecutionProvider")
            result = json.loads((manifest / "out" / "results.jsonl").read_bytes())
        self.assertEqual(result["status"], "DIRECT_VALIDATED")
        self.assertEqual(result["oracle"], "Independent NumPy reference for com.microsoft.Gelu")

    def test_integer_blackman_reference_keeps_exact_center_sample(self):
        fixture = precision_case("BlackmanWindow", 28, TensorProto.INT32)
        reference = onnx.reference.ReferenceEvaluator(fixture.model).run(None, fixture.inputs)
        np.testing.assert_array_equal(fixture.expected[0], np.array([0, 0, 1, 0], dtype=np.int32))
        np.testing.assert_array_equal(fixture.expected[0], reference[0])

    def test_resume_rejects_changed_reference_or_runtime_configuration(self):
        fixture = precision_case("BlackmanWindow", 28, TensorProto.INT32)
        schema = onnx.defs.get_schema("BlackmanWindow", 28, "")
        record = fixture_record("BlackmanWindow", schema, fixture, exercised_types(fixture, schema))
        with TemporaryDirectory() as temp:
            manifest = Path(temp)
            cases = manifest / "fixtures.jsonl"
            (manifest / "inventory.json").write_text('{"model_opset":28,"fixture_count":1}', encoding="utf-8")
            cases.write_text(json.dumps(record) + "\n", encoding="utf-8")
            output = manifest / "cpu"
            provider = "CPUExecutionProvider"
            run(manifest, output, provider, runtime_context={"fixture_timeout": 120})
            journal = output / "results.jsonl"
            original = journal.read_bytes()
            self.assertEqual(json.loads(original)["status"], "DIRECT_VALIDATED")
            # Resume the same run through an incomplete final write.
            with journal.open("ab") as stream:
                stream.write(b'{"partial"')
            with patch("typed_coverage.execute", side_effect=AssertionError("Completed case ran again")):
                run(manifest, output, provider, runtime_context={"fixture_timeout": 120})
            self.assertEqual(journal.read_bytes(), original)
            with self.assertRaisesRegex(ValueError, "runtime configuration changed"):
                run(manifest, output, provider, runtime_context={"fixture_timeout": 60})
            record["expected"] = [encode_value(np.zeros(4, dtype=np.int32))]
            cases.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fixture manifest"):
                run(manifest, output, provider, runtime_context={"fixture_timeout": 120})
            self.assertEqual(journal.read_bytes(), original)
            run(manifest, manifest / "new-cpu", provider, runtime_context={"fixture_timeout": 120})
            result = json.loads((manifest / "new-cpu" / "results.jsonl").read_bytes())
            self.assertEqual(result["status"], "OUTPUT_MISMATCH")

    def test_initialization_failure_preserves_the_original_diagnostic(self):
        fixture = precision_case("BlackmanWindow", 28, TensorProto.INT32)
        schema = onnx.defs.get_schema("BlackmanWindow", 28, "")
        record = fixture_record("BlackmanWindow", schema, fixture, exercised_types(fixture, schema))
        error = UnicodeDecodeError("utf-8", b"DirectML: invalid argument \x92 (0x80070057)", 27, 28, "invalid start byte")
        with patch("typed_coverage.ort.InferenceSession", side_effect=error) as session:
            result = execute(record, "DmlExecutionProvider", Path("test-profile"))
        self.assertFalse(session.call_args.kwargs["enable_fallback"])
        self.assertEqual(result["status"], "SESSION_ERROR")
        self.assertEqual(result["failure_phase"], "session_creation")
        self.assertIn("DirectML: invalid argument", result["detail"])
        self.assertIn("0x80070057", result["detail"])

    def test_device_loss_checkpoints_the_case_before_restarting(self):
        fixture = precision_case("BlackmanWindow", 28, TensorProto.INT32)
        schema = onnx.defs.get_schema("BlackmanWindow", 28, "")
        case = fixture_record("BlackmanWindow", schema, fixture, exercised_types(fixture, schema))
        cases = [case, {**case, "id": "BlackmanWindow:second"}]
        with TemporaryDirectory() as temp:
            manifest = Path(temp)
            (manifest / "inventory.json").write_text('{"model_opset":28,"fixture_count":2}', encoding="utf-8")
            (manifest / "fixtures.jsonl").write_text(''.join(json.dumps(row) + "\n" for row in cases), encoding="utf-8")
            output = manifest / "dml"
            provider = "DmlExecutionProvider"
            with patch("typed_coverage.ort.get_available_providers", return_value=[provider, "CPUExecutionProvider"]):
                with patch("typed_coverage.execute", return_value={"status": "SESSION_ERROR", "detail": "0x887A0005", "executed": False}) as failed:
                    self.assertTrue(run(manifest, output, provider, restart_on_device_error=True))
                failed.assert_called_once()
                with patch("typed_coverage.execute", return_value={"status": "DIRECT_VALIDATED", "executed": True}) as healthy:
                    self.assertFalse(run(manifest, output, provider, restart_on_device_error=True))
                healthy.assert_called_once()
            outcomes = [json.loads(line) for line in (output / "results.jsonl").read_bytes().splitlines()]
            self.assertEqual([row["id"] for row in outcomes], [row["id"] for row in cases])
            self.assertEqual(outcomes[0]["provider_device_error"], "DXGI_ERROR_DEVICE_REMOVED")

    def test_bfloat16_binding_round_trips_real_dtype(self):
        model = helper.make_model_gen_version(helper.make_graph(
            [helper.make_node("Identity", ["X"], ["Y"])], "identity",
            [helper.make_tensor_value_info("X", TensorProto.BFLOAT16, [2])],
            [helper.make_tensor_value_info("Y", TensorProto.BFLOAT16, [2])],
        ), opset_imports=[helper.make_opsetid("", 22)])
        from typed_fixtures import Fixture

        data = np.array([1.5, -2.0], dtype=ml_dtypes.bfloat16)
        fixture = Fixture("bf16_control", model, {"X": data}, [data], "exact identity")
        schema = onnx.defs.get_schema("Identity", 22, "")
        record = fixture_record("Identity", schema, fixture, exercised_types(fixture, schema))
        record = json.loads(json.dumps(record))
        with TemporaryDirectory() as temp:
            result = execute(record, "CPUExecutionProvider", Path(temp) / "identity")
        self.assertEqual(result["validation"], "PASS", result)
        self.assertEqual(result["status"], "DIRECT_VALIDATED", result)

    def test_supplement_fixtures_declare_precision_correctly(self):
        rms = precision_case("RMSNormalization", 28, TensorProto.FLOAT16)
        self.assertEqual(rms.expected[0].dtype, np.dtype("float16"))
        optional = container_case("Optional", 28, TensorProto.BFLOAT16)
        self.assertTrue(needs_typed_binding(optional.model))

    def test_control_flow_and_optional_sequence_bind_declared_types(self):
        fixtures = (("If", "seq(tensor(int64))"), ("OptionalGetElement", "optional(seq(tensor(int64)))"))
        for operator, signature in fixtures:
            with self.subTest(operator=operator):
                fixture = build_case(operator, 28, signature)
                schema = onnx.defs.get_schema(operator, 28, "")
                types = exercised_types(fixture, schema)
                self.assertIn(signature, {dtype for _, dtype in types})
                np.testing.assert_array_equal(fixture.expected[0][0], np.array([0, 1], dtype=np.int64))
