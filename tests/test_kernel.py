import ast
from pathlib import Path


def test_prepared_kernel_requires_pins_and_defaults_to_no_training():
    source = Path(__file__).resolve().parents[1] / "kaggle/main.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    constants = {n.targets[0].id:ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    assert constants["TRAINING_PERMITTED"] is False
    assert constants["TRAINING_AUTHORIZATION"] is None
    assert constants["SOURCE_COMMIT"] == "RENDER_REQUIRED"
    assert constants["ARTIFACT_HASHES_SHA256"] == "RENDER_REQUIRED"
    assert constants["MODEL_REVISION"] == "RENDER_REQUIRED"
