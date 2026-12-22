from evalkit.__main__ import main
from evalkit.sdk import traced


def test_cli_run_and_gate(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'cli.sqlite'}")
    assert main(["run", "--dataset", "datasets/support_qa.jsonl", "--target", "demo-extractive"]) == 0
    run_id = capsys.readouterr().out.split()[1]
    assert main(["gate", run_id, "--config", "gates.yml"]) == 0
    capsys.readouterr()
    assert main(["run", "--dataset", "datasets/support_qa.jsonl", "--target", "demo-chatty"]) == 0
    bad_id = capsys.readouterr().out.split()[1]
    assert main(["gate", bad_id, "--baseline", run_id]) == 1


def test_sdk_without_url_does_nothing_and_returns_the_result():
    @traced(app="demo", name="answer", model="m")
    def answer(question):
        return {"output": f"echo {question}"}
    assert answer("hi") == {"output": "echo hi"}


def test_latest_and_previous_shortcuts():
    assert main(["run", "--dataset", "datasets/support_qa.jsonl", "--target", "demo-extractive"]) == 0
    assert main(["run", "--dataset", "datasets/support_qa.jsonl", "--target", "demo-chatty"]) == 0
    assert main(["gate", "latest", "--baseline", "previous", "--config", "gates.yml"]) == 1   # chatty fails vs extractive
    assert main(["compare", "previous", "latest"]) == 0
