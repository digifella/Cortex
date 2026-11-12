"""Legacy graph extraction retains structured output without a pickle-backed cache."""
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cortex_engine import graph_extraction_worker as worker


SCHEMA = {
    "type": "object",
    "properties": {"name": {"$ref": "#/$defs/name"}},
    "required": ["name"],
    "additionalProperties": False,
    "$defs": {"name": {"type": "string"}},
}


def invoke(monkeypatch, capsys, schema, response):
    client = Mock()
    client.generate.return_value = SimpleNamespace(response=response)
    factory = Mock(return_value=client)
    monkeypatch.setattr(worker.ollama, "Client", factory)
    monkeypatch.setattr(worker.sys, "argv", ["worker", "--model-name", "local-model",
                                            "--schema-str", schema])
    monkeypatch.setattr(worker.sys, "stdin", io.StringIO("Extract the name."))
    with pytest.raises(SystemExit) as stopped:
        worker.main()
    return stopped.value.code, capsys.readouterr(), factory, client


def test_native_schema_generation_preserves_json_stdout(monkeypatch, capsys):
    code, output, _factory, client = invoke(monkeypatch, capsys, json.dumps(SCHEMA), '{"name":"Sample"}')
    assert code == 0
    assert json.loads(output.out) == {"name": "Sample"}
    client.generate.assert_called_once_with(model="local-model", prompt="Extract the name.", format=SCHEMA)


@pytest.mark.parametrize("schema", ["not JSON", "true", '{"type":"not-a-schema-type"}'])
def test_invalid_schema_fails_before_calling_model(monkeypatch, capsys, schema):
    code, output, factory, _client = invoke(monkeypatch, capsys, schema, '{}')
    assert code == 1
    assert output.out == ""
    factory.assert_not_called()


@pytest.mark.parametrize("response", ["not JSON", '{"name":42}', '{}'])
def test_invalid_model_output_fails_without_success_stdout(monkeypatch, capsys, response):
    code, output, _factory, _client = invoke(monkeypatch, capsys, json.dumps(SCHEMA), response)
    assert code == 1
    assert output.out == ""


def test_external_schema_reference_cannot_make_network_request(monkeypatch, capsys):
    import socket

    connect = Mock(side_effect=AssertionError("Schema validation must not access the network"))
    monkeypatch.setattr(socket, "create_connection", connect)
    code, output, _factory, _client = invoke(
        monkeypatch, capsys, '{"$ref":"https://example.invalid/untrusted-schema"}', '{}')
    assert code == 1
    assert output.out == ""
    connect.assert_not_called()
