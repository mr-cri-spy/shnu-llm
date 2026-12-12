import importlib.util, os
spec = importlib.util.spec_from_file_location("ck", os.path.join(os.path.dirname(__file__), "..", "scripts", "check_kaggle.py"))
ck = importlib.util.module_from_spec(spec); spec.loader.exec_module(ck)


def test_missing():
    assert ck.credential_status({})["ready"] is False


def test_user_only_not_ready():
    assert ck.credential_status({"KAGGLE_USERNAME": "u"})["ready"] is False


def test_ready_with_key_or_token():
    assert ck.credential_status({"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"})["ready"]
    assert ck.credential_status({"KAGGLE_USERNAME": "u", "KAGGLE_API_TOKEN": "t"})["ready"]


def test_values_never_printed(capsys, monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "secretuser"); monkeypatch.setenv("KAGGLE_KEY", "secretkey")
    ck.main([])
    out = capsys.readouterr().out
    assert "secretuser" not in out and "secretkey" not in out
