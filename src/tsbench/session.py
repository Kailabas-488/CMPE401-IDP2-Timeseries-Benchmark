"""Session plumbing: where the code is running, where results go, and how they get home.

The notebooks run in one of two places:

* **On a Colab server** (kernel picked through the Colab extension in VS Code, or in the
  Colab web UI). The server is a fresh Linux machine that cannot see the files on your
  computer, so the first notebook cell clones the repository onto it. Results are
  written into that clone and pushed back to GitHub run by run, so a disconnect loses
  at most the run in progress. On your computer, `git pull` brings them home.
* **On your own computer** (a local Python kernel). Results land directly in `results/`.

Nothing here is needed to understand the models.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

TOKEN_ENV = "GITHUB_TOKEN"

_PUSH_HELP = """\
Could not push the results to GitHub. They are still on this server under results/.
Most likely the token is read-only. Create a fine-grained token for this repo with
'Contents: Read and write', then run:

    session.set_token()      # asks for the new token
    session.sync_results()

Or take the files by hand: run session.zip_results(), then in VS Code open the Colab
view in the activity bar, right-click the zip under /content and choose Download.
"""


def on_colab() -> bool:
    """True on any Colab runtime, whether it is driven from VS Code or the browser."""
    return "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules


def _scrub(text: str) -> str:
    """Remove credentials from text before it is printed."""
    return re.sub(r"(https?://)[^@/\s]+@", r"\1***@", text or "")


def _git(repo, *args) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(["git", "-C", str(repo), *args], env=env, capture_output=True, text=True)


def _repo(repo_dir=None) -> Path:
    return Path(repo_dir or Path.cwd()).resolve()


def code_commit(repo_dir=None) -> str | None:
    """Short hash of the last commit that touched code or configs ('+dirty' if edited since).

    Saved in every run's env.json, so each result can be traced to the exact code.
    """
    repo = _repo(repo_dir)
    paths = ["src", "configs", "scripts"]
    r = _git(repo, "log", "-1", "--format=%h", "--", *paths)
    if r.returncode or not r.stdout.strip():
        return None
    dirty = _git(repo, "status", "--porcelain", "--", *paths).stdout.strip()
    return r.stdout.strip() + ("+dirty" if dirty else "")


def start(repo_dir=None, needs_gpu: bool = False):
    """Print where the notebook is running and return (OUTPUT_ROOT, FIG_DIR)."""
    import keras
    import tensorflow as tf

    repo = _repo(repo_dir)
    out = repo / "results"
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)

    gpus = tf.config.list_physical_devices("GPU")
    where = "Colab server" if on_colab() else "this computer"
    print(f"TensorFlow {tf.__version__} | Keras {keras.__version__}")
    print(f"Running on: {where} | {'GPU' if gpus else 'CPU only'}")
    print(f"Code version: {code_commit(repo) or 'unknown (not a git checkout)'}")
    print(f"Results -> {out}")
    if needs_gpu and not gpus:
        print("\nWARNING: no GPU. This notebook takes many hours on a CPU and minutes on a GPU.\n"
              "In VS Code: Select Kernel > Colab > New Colab Server, and pick a T4 GPU.")
    if gpus and not needs_gpu:
        print("\nNote: this notebook does not need a GPU. A CPU server is slower but uses far\n"
              "fewer compute units; the data pipeline, not the model, is the bottleneck here.")
    return out, fig


# ------------------------------------------------------------------ getting results home


def _ask_token(prompt: str) -> str:
    token = os.environ.get(TOKEN_ENV, "").strip()
    if not token:
        from getpass import getpass

        try:
            token = getpass(prompt).strip()   # VS Code shows an input box at the top of the window
        except Exception:
            token = ""
    if not token:
        raise RuntimeError(
            "No token entered. If no input box appeared, see 'If the token prompt does not "
            "appear' in docs/colab_workflow.md."
        )
    os.environ[TOKEN_ENV] = token
    return token


def set_token(repo_dir=None) -> None:
    """Ask for a (new) GitHub token and use it for this server's copy of the repo."""
    repo = _repo(repo_dir)
    os.environ.pop(TOKEN_ENV, None)
    token = _ask_token("GitHub token (Contents: Read and write): ")
    url = _git(repo, "remote", "get-url", "origin").stdout.strip()
    url = re.sub(r"^(https?://)(?:[^@/]+@)?", rf"\g<1>{token}@", url)
    _git(repo, "remote", "set-url", "origin", url)


def _origin_has_token(repo) -> bool:
    return bool(re.match(r"^https?://[^@/]+@", _git(repo, "remote", "get-url", "origin").stdout.strip()))


def _ensure_identity(repo) -> None:
    """Commit as the repository's own author (taken from the latest commit)."""
    if _git(repo, "config", "user.email").stdout.strip():
        return
    who = _git(repo, "log", "-1", "--format=%an%n%ae").stdout.strip().splitlines()
    name, email = who if len(who) == 2 else ("Colab run", "colab-run@users.noreply.github.com")
    _git(repo, "config", "user.name", name)
    _git(repo, "config", "user.email", email)


def sync_results(message: str = "Add results", repo_dir=None) -> bool:
    """Commit everything new under results/ and push it to GitHub.

    On a local kernel this does nothing: the files are already in your repo folder.
    Returns True when there is nothing left on the server that is not also on GitHub.
    """
    repo = _repo(repo_dir)
    if not on_colab():
        print(f"Local kernel: results are already in {repo / 'results'}. Commit them with git when ready.")
        return True

    _ensure_identity(repo)
    _git(repo, "add", "-A", "results")
    if _git(repo, "diff", "--cached", "--quiet").returncode != 0:
        r = _git(repo, "commit", "-q", "-m", message)
        if r.returncode:
            print("git commit failed:", _scrub(r.stderr).strip())
            return False
    elif not _git(repo, "log", "@{u}..HEAD", "--oneline").stdout.strip():
        print("Nothing new to save.")
        return True

    for attempt in range(2):
        _git(repo, "pull", "-q", "--rebase")          # in case you pushed from your computer meanwhile
        r = _git(repo, "push", "-q", "origin", "HEAD")
        if r.returncode == 0:
            subject = _git(repo, "log", "-1", "--format=%s").stdout.strip()
            print(f"Saved to GitHub: {subject}")
            return True
        if attempt == 0 and not _origin_has_token(repo):
            try:                                      # public repo cloned without a token
                set_token(repo)
                continue
            except RuntimeError as e:
                print(e)
        break
    print(_PUSH_HELP)
    return False


def zip_results(repo_dir=None) -> Path:
    """Fallback when pushing is not possible: pack results/ into one zip under /content."""
    import shutil

    repo = _repo(repo_dir)
    target = repo.parent / f"results_{time.strftime('%Y%m%d_%H%M')}"
    path = Path(shutil.make_archive(str(target), "zip", root_dir=repo, base_dir="results"))
    print(f"Wrote {path}\nIn VS Code: Colab view (activity bar) > right-click the file > Download.\n"
          "Unzip it into the repo folder on your computer.")
    return path


def release_runtime() -> None:
    """Shut down the Colab server so that it stops using compute units.

    Everything on the server is deleted, so call this only after sync_results().
    Does nothing on a local kernel.
    """
    if not on_colab():
        return
    print("Releasing the Colab server. The kernel will disconnect; that is expected.")
    try:
        from google.colab import runtime

        runtime.unassign()
    except Exception as e:  # pragma: no cover - only reachable on Colab
        print(f"Could not release it automatically ({type(e).__name__}).\n"
              "In VS Code run 'Colab: Remove Server' from the command palette.")
