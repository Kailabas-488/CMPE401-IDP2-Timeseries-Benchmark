"""The git plumbing that carries results from a Colab server back to GitHub.

A local bare repository stands in for GitHub, so these tests need no network.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tsbench import session

ROOT = Path(__file__).resolve().parents[1]


def git(cwd, *args):
    r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.fixture
def remote_and_clone(tmp_path):
    """A 'GitHub' repo with one commit by the project author, plus the server's clone of it."""
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "results").mkdir()
    (seed / "src" / "code.py").write_text("x = 1\n")
    (seed / "results" / "README.md").write_text("results\n")
    git(seed, "init", "-q", "-b", "main")
    git(seed, "-c", "user.name=Project Author", "-c", "user.email=author@example.com", "add", "-A")
    git(seed, "-c", "user.name=Project Author", "-c", "user.email=author@example.com", "commit", "-q", "-m", "init")
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(remote)], check=True)
    clone = tmp_path / "server" / "repo"
    subprocess.run(["git", "clone", "-q", str(remote), str(clone)], check=True)
    return remote, clone


@pytest.fixture
def as_colab(monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    monkeypatch.setenv("HOME", os.environ.get("HOME", "/tmp"))
    # no global git identity, as on a fresh Colab server
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)


def test_scrub_hides_tokens():
    msg = "fatal: unable to access 'https://github_pat_SECRET@github.com/u/r.git/'"
    assert "SECRET" not in session._scrub(msg)
    assert "https://***@github.com/u/r.git" in session._scrub(msg)


def test_code_commit_tracks_code_and_flags_edits(remote_and_clone):
    _, clone = remote_and_clone
    first = session.code_commit(clone)
    assert first == git(clone, "log", "-1", "--format=%h")
    (clone / "src" / "code.py").write_text("x = 2\n")
    assert session.code_commit(clone) == first + "+dirty"
    assert session.code_commit(clone.parent) is None  # not a git checkout


def test_sync_pushes_results_as_the_project_author(remote_and_clone, as_colab, capsys):
    remote, clone = remote_and_clone
    run = clone / "results" / "lstm" / "baseline" / "seed0"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps({"ok": True}))
    (run / "best.weights.h5").write_text("not tracked")          # ignored by .gitignore in the real repo

    assert session.sync_results("Results: lstm/baseline seed 0", clone) is True
    assert "Saved to GitHub" in capsys.readouterr().out
    assert git(remote, "log", "-1", "--format=%s|%an|%ae") == "Results: lstm/baseline seed 0|Project Author|author@example.com"
    assert "results/lstm/baseline/seed0/metrics.json" in git(remote, "ls-tree", "-r", "--name-only", "HEAD")
    # the commit touched results only, so the recorded code version is unchanged
    assert session.code_commit(clone) == git(clone, "log", "-1", "--format=%h", "--", "src")

    assert session.sync_results("again", clone) is True          # nothing new: no empty commit
    assert "Nothing new" in capsys.readouterr().out
    assert git(remote, "rev-list", "--count", "HEAD") == "2"


def test_sync_survives_a_push_from_your_computer_meanwhile(remote_and_clone, as_colab, tmp_path):
    remote, clone = remote_and_clone
    laptop = tmp_path / "laptop"
    subprocess.run(["git", "clone", "-q", str(remote), str(laptop)], check=True)
    (laptop / "README.md").write_text("edited on the laptop\n")
    git(laptop, "-c", "user.name=A", "-c", "user.email=a@example.com", "add", "-A")
    git(laptop, "-c", "user.name=A", "-c", "user.email=a@example.com", "commit", "-q", "-m", "laptop edit")
    git(laptop, "push", "-q")

    (clone / "results" / "new.json").write_text("{}")
    assert session.sync_results("Results: new", clone) is True
    names = git(remote, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    assert "README.md" in names and "results/new.json" in names


def test_sync_reports_failure_and_keeps_results(remote_and_clone, as_colab, capsys):
    _, clone = remote_and_clone
    git(clone, "remote", "set-url", "origin", "https://token123@invalid.invalid/u/r.git")
    (clone / "results" / "new.json").write_text("{}")
    assert session.sync_results("Results: new", clone) is False
    out = capsys.readouterr().out
    assert "Could not push" in out and "token123" not in out
    assert (clone / "results" / "new.json").exists()


def test_sync_is_a_no_op_on_a_local_kernel(remote_and_clone, monkeypatch, capsys):
    remote, clone = remote_and_clone
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delitem(__import__("sys").modules, "google.colab", raising=False)
    (clone / "results" / "new.json").write_text("{}")
    assert session.sync_results("x", clone) is True
    assert "Local kernel" in capsys.readouterr().out
    assert git(remote, "rev-list", "--count", "HEAD") == "1"
    session.release_runtime()                                     # also a no-op locally


def test_zip_results(remote_and_clone):
    _, clone = remote_and_clone
    path = session.zip_results(clone)
    assert path.exists() and path.suffix == ".zip" and path.parent == clone.parent


# --------------------------------------------------------------- the notebooks' first cell


def _setup_cell(name):
    nb = json.loads((ROOT / "notebooks" / name).read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    return next(s for s in cells if "GITHUB_REPO =" in s)


def test_all_notebooks_share_one_setup_cell():
    a, b, c = (_setup_cell(n) for n in ("01_transformer_baseline.ipynb", "02_lstm_baseline.ipynb", "03_lstm_experiments.ipynb"))
    assert a.replace("needs_gpu=True", "needs_gpu=False") == b == c
    d = _setup_cell("01b_transformer_channels_first.ipynb")
    assert d == a                       # also a GPU notebook
    assert "userdata" not in b          # Colab Secrets do not work from VS Code
    assert "drive.mount" not in b


@pytest.mark.parametrize("private", [False, True])
def test_setup_cell_clones_the_repo_on_a_colab_server(tmp_path, monkeypatch, private):
    """Run the real cell with GitHub swapped for a local bare repo (public and private paths)."""
    remote = tmp_path / "hub" / "u" / "repo.git"
    remote.parent.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    work = tmp_path / "work"
    subprocess.run(["git", "clone", "-q", str(remote), str(work)], check=True, capture_output=True)
    (work / "src").mkdir()
    subprocess.run(["cp", "-r", str(ROOT / "src" / "tsbench"), str(work / "src" / "tsbench")], check=True)
    git(work, "-c", "user.name=A", "-c", "user.email=a@example.com", "add", "-A")
    git(work, "-c", "user.name=A", "-c", "user.email=a@example.com", "commit", "-q", "-m", "code")
    git(work, "push", "-q", "origin", "HEAD:main")

    content = tmp_path / "content"
    content.mkdir()
    cell = _setup_cell("02_lstm_baseline.ipynb")
    cell = cell.replace('GITHUB_REPO = "Kailabas-488/CMPE401-IDP2-Timeseries-Benchmark"', 'GITHUB_REPO = "u/repo"')
    cell = cell.replace('Path("/content")', f'Path("{content}")')
    public_url = 'f"https://github.com/{GITHUB_REPO}.git"'
    token_url = """f"https://{os.environ['GITHUB_TOKEN']}@github.com/{GITHUB_REPO}.git\""""
    assert public_url in cell and token_url in cell
    good = f'"file://{remote}"'
    bad = f'"file://{tmp_path}/does-not-exist.git"'
    cell = cell.replace(public_url, bad if private else good).replace(token_url, good)

    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    monkeypatch.setenv("GITHUB_TOKEN", "dummy")       # so the cell does not stop to ask for one
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.path", list(__import__("sys").path))
    ns = {}
    exec(compile(cell, "setup_cell", "exec"), ns)
    assert ns["repo_dir"] == content / "repo" and (content / "repo" / ".git").exists()
    assert ns["OUTPUT_ROOT"] == (content / "repo" / "results").resolve()
    assert Path.cwd() == (content / "repo").resolve()

    exec(compile(cell, "setup_cell", "exec"), ns)      # running it again just pulls
