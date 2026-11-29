# Running the notebooks: VS Code with a Colab server

The notebooks open in VS Code on your computer, but their code runs on a Colab server
(picked as the kernel through the Colab extension). The server is a fresh Linux machine
that **cannot see the files on your computer**, so GitHub carries everything between
the two.

```
Your computer (VS Code)                 GitHub                       Colab server
notebooks, src/, README  ──git push──▶  code  ──clone / pull──▶  /content/CMPE401-IDP2-Timeseries-Benchmark
          ▲                                                              │ trains, writes results/
          └──────────git pull──────  results  ◀──push after every run────┘
```

## Which server for which notebook

| Notebook | Server | Expect | Why |
|---|---|---|---|
| `01_transformer_baseline` | **T4 GPU** | 15–20 min | Attention over 500 time steps. About 7 min per epoch on a 2-core CPU, for up to 150 epochs. |
| `01b_transformer_channels_first` | **T4 GPU** | about 40 min | Same model with the pooling behind the published output, up to 150 epochs. |
| `02_lstm_baseline` | **CPU** | about 15 min | 5,153 parameters. Much of each step is the data pipeline, which a GPU does not speed up. |
| `03_lstm_experiments` | **CPU** | 4–5 h for all 15 runs | Same reason. Resumable, so it can be split over sittings. |

A server keeps using compute units for as long as it is attached, even when idle. The last
cell of notebooks 01 and 03 pushes the results and then shuts the server down
(`RELEASE_RUNTIME = True`). The VS Code status bar shows the current consumption rate.

## One-time setup

1. **Push your code.** The server only ever sees what is on GitHub.
   ```
   git add -A
   git commit -m "Describe the change"
   git push
   ```
2. **Create a GitHub token** for the server: GitHub → Settings → Developer settings →
   *Fine-grained tokens* → Generate new token.
   - Repository access: **only** this repository.
   - Permissions → Contents: **Read and write** (read to clone the private repo, write to push results).
   - Expiration: shortly after the due date.

   Keep it in your password manager. Never paste it into a notebook cell.
3. In VS Code, install the **Colab** and **Jupyter** extensions and sign in to Colab.

## Each session

1. Open a notebook from this repo in VS Code.
2. **Select Kernel → Colab → New Colab Server**, and choose CPU or T4 GPU from the table above.
   (Or pick a server you already have running.)
3. **Run All.** On a new server, an input box at the top of VS Code asks for the token once.
4. Each finished run prints `Saved to GitHub: …`.
5. On your computer, bring the results home:
   ```
   git pull --rebase --autostash
   ```
6. Save the notebook. Commit it if you want its outputs in the repo.

## What happens when…

| Situation | What to do |
|---|---|
| The server disconnects mid-run | Connect a new server and Run All again. Finished runs came back with the clone and are skipped. |
| You changed `src/` or `configs/` | Commit and push first, then rerun the notebook's first cell (it pulls). Notebook cells themselves run as they are in VS Code. |
| "The server's copy of the repo is older than this notebook" | You have commits that are not on GitHub yet. `git push`, then rerun the first cell. |
| "Could not push the results to GitHub" | The token is probably read-only. Run `session.set_token()` with a read-and-write token, then `session.sync_results()`. Or run `session.zip_results()` and download the zip from the Colab view in the activity bar. |
| You are done but the server is still listed | Command palette → **Colab: Remove Server**. |

### If the token prompt does not appear

Run this in a new cell, type the token into the box, then rerun the first cell:

```python
import os, ipywidgets as w
box = w.Password(description="Token:")
box.observe(lambda change: os.environ.__setitem__("GITHUB_TOKEN", change["new"]), names="value")
box
```

## Why not Colab Secrets or Google Drive?

- Colab Secrets (`userdata.get`) only work in the Colab web UI. From VS Code the call fails,
  according to the extension's [known issues](https://github.com/googlecolab/colab-vscode/wiki/Known-Issues-and-Workarounds),
  so the notebooks ask for the token instead.
- Drive is not needed: every finished run is already safe on GitHub, with the commit history
  as a record of when each experiment ran.

## Other ways to run

- **Colab web UI:** open the notebook from GitHub and Run all. The same first cell works; the
  token prompt appears under the cell.
- **Local kernel:** choose a local Python environment with the packages in `requirements.txt`.
  Results are written straight into `results/`, and nothing is pushed for you.
- **Command line:** `python scripts/run.py …` (see the README).

Every run records where it ran (`env.json`: library versions, GPU or CPU, and the code commit),
so time per epoch is only compared between runs on the same hardware.
