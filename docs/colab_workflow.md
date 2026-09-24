# Colab workflow

The code lives in GitHub, runs in Colab, and saves its outputs to Google Drive.

```
GitHub repo (private) ──clone──▶ Colab runtime ──writes──▶ Drive: MyDrive/cmpe401_outputs/
        ▲                                                        │
        └──────────── commit results/ (copy from Drive, or push cell) ◀┘
```

## One-time setup

1. **Create a GitHub token** so Colab can clone the private repo:
   GitHub → Settings → Developer settings → *Fine-grained tokens* → Generate.
   - Repository access: **only** this repo.
   - Permissions → Contents: **Read-only** (use **Read and write** only if you want the optional push cell in notebook 03).
   - Set an expiry after the due date (e.g. end of December 2026).
2. **Add it to Colab Secrets.** In any Colab notebook, open the key icon in the left sidebar →
   *Add new secret* → name `GITHUB_TOKEN`, paste the token, and turn on *Notebook access*.
   Never paste the token into a notebook cell.
3. **Set the repo name** in the first cell of each notebook:
   `GITHUB_REPO = "your-username/cmpe401-timeseries-benchmark"`.

## Each session

1. In Colab: *File → Open notebook → GitHub*, tick *Include private repos*, and pick a notebook.
2. *Runtime → Change runtime type → T4 GPU*.
3. *Run all*. The first cell clones (or pulls) the repo and mounts Drive.
4. To keep a notebook's outputs in the repo: *File → Save a copy in GitHub*.
5. Bring results home: copy `MyDrive/cmpe401_outputs/*` into `results/` locally and commit,
   or use the push cell at the end of notebook 03.

## Free-tier notes

- Free Colab GPU time is limited and sessions disconnect when idle. Runs that have finished
  are skipped when you rerun, so after a disconnect just rerun the sweep cell.
- Colab only sees code that has been pushed to GitHub (the first cell runs `git pull`).
  If you edit `src/` locally, push before rerunning in Colab.
- Record which GPU each run used (it is saved automatically in `env.json`). Time per epoch
  is only comparable between runs on the same GPU type.
