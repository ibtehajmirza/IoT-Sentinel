import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SCRIPT = textwrap.dedent("""
    import sys
    sys.path.insert(0, r"{root}")
    from streamlit.testing.v1 import AppTest
    pages = ["Dashboard","Dataset Explorer","Traffic Analysis","Attack Classification",
             "Model Comparison","Explainable AI","Threat Intelligence","About"]
    at = AppTest.from_file(r"{root}/app.py", default_timeout=60); at.run()
    for p in pages:
        at.session_state["page"] = p; at.run()
        assert not at.exception, (p, [e.value for e in at.exception])
        assert not at.error, (p, [e.value for e in at.error])
    print("OK")
""")


def test_all_pages_render_in_empty_state(tmp_path):
    for d in ("dataset", "models", "reports"):
        (tmp_path / d).mkdir()
    env = {**os.environ, "IOT_SENTINEL_HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, "-c", SCRIPT.format(root=ROOT)], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-1500:]


TRAINED_SCRIPT = textwrap.dedent("""
    import sys
    sys.path.insert(0, r"{root}")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(r"{root}/app.py", default_timeout=90); at.run()
    for p in ["Model Comparison", "About", "Dashboard"]:
        at.session_state["page"] = p; at.run()
        assert not at.exception, (p, [e.value for e in at.exception])
    at.session_state["page"] = "Model Comparison"; at.run()
    text = " ".join(m.value for m in at.markdown) + " ".join(i.value for i in at.info)
    assert "Same split for every algorithm" in text, "split box missing"
    assert "performed best" in text, "discussion missing"
    at.session_state["page"] = "About"; at.run()
    assert "Group members" in " ".join(m.value for m in at.markdown), "group card missing"
    print("OK")
""")


def test_comparison_and_about_pages_with_trained_models(tmp_path):
    """Train on the artificial fixture, then render the pages that show the project-requirement content."""
    sys.path.insert(0, str(ROOT))
    from tests.fixture_data import make_fixture
    for d in ("dataset", "models", "reports"):
        (tmp_path / d).mkdir()
    make_fixture(150).to_csv(tmp_path / "dataset" / "fixture.csv", index=False)
    env = {**os.environ, "IOT_SENTINEL_HOME": str(tmp_path)}
    tr = subprocess.run([sys.executable, "-m", "src.train_models", "--mode", "quick", "--skip-generalisation"],
                        cwd=ROOT, env=env, capture_output=True, text=True)
    assert tr.returncode == 0, tr.stderr[-1500:]
    r = subprocess.run([sys.executable, "-c", TRAINED_SCRIPT.format(root=ROOT)], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "OK" in r.stdout, (r.stdout[-800:], r.stderr[-1500:])
