"""Static checks on the Dockerfile (docker daemon is not available in CI/cycles)."""
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
D = open(os.path.join(ROOT, "Dockerfile")).read()
IGN = open(os.path.join(ROOT, ".dockerignore")).read().split()


def test_non_root_user_and_healthcheck_and_entrypoint():
    assert "\nUSER shnu" in D and "HEALTHCHECK" in D and "ENTRYPOINT" in D
    assert D.index("USER shnu") > D.index("useradd")


def test_cpu_torch_and_no_weights_copied():
    assert "whl/cpu" in D
    assert "COPY . " not in D
    for pat in ("*.pt", "*.safetensors", "*.npy", "checkpoints/"):
        assert pat in IGN


def test_entrypoint_serves_verified_bundle():
    assert '"serve"' in D and '"--bundle"' in D
