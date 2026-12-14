# Contributing

## Agent instructions

Open the repository root in your coding agent. [AGENTS.md](AGENTS.md)
contains the project instructions. [CLAUDE.md](CLAUDE.md) imports them for
Claude Code. Set up personal agent settings and sign-ins on each machine.

## Develop and verify

Check `git status --short --branch` and inspect the relevant code before
editing. Use a short-lived topic branch when a change needs its own checkout.
Install the package in the checkout environment as described in the [README](README.md).

Run the unit suite and dependency check from the repository root.

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe -m pip check
```

GitHub Actions runs the synthetic suite on pushes and supports manual
dispatch. The Windows matrix checks the declared minimum Python 3.11 and
the recorded Python 3.13 runtime dependencies. To reproduce the latter in a
Windows x64 Python 3.13 environment, install with
`python -m pip install -c requirements/windows-py313.txt -e '.[windows]'`.
When updating these pins, run the tests and compare the affected live behavior
with the saved baseline. A separate Python 3.13 job installs CPU PyTorch so
`tests/test_learning.py` also runs in continuous integration.
[Test workflow](.github/workflows/test.yml)

To run the learning tests, install the optional dependencies described in
[Train the learning player](README.md#train-the-learning-player).

For changes to capture, timing, input or outcome detection, also run the demo
against the affected scenario. Use `--channel msedge --attempts 5` for the
opening regression. Give full-level evaluations enough time to finish using
`--seconds`. Review the outcomes in the JSON report. A successful process
exit means that the evaluation ran.

Keep live evidence in the project's run directory. The default on this
Windows machine is `V:\runs\geometrydash-game--ai-controler`. Pass a new file
in the reserved run directory to `--report`. Save the command, versions and
artifact hashes with the run. Synthetic test cases belong under `tests/`.

## Commit and push

1. Give each commit one reviewable purpose. Keep a behavior change with the
   regression test and usage change it needs. Keep independent research notes
   or tool changes in their own commits. Prefer a working, testable revision
   at each step.
2. Stage named paths or selected hunks. Inspect `git diff --cached` and
   `git diff --cached --check`. Confirm that run artifacts and unrelated work
   are outside the staged diff. Use an English imperative subject that names
   the change.
3. Before an authorized push, check `git status --short --branch` and the
   configured remote destination. Fetch the target branch and inspect the
   outgoing commits, for example `git log --oneline origin/main..HEAD`.
4. Advance `main` to the tested commits when they are ready to sync. Use
   `git merge --ff-only <branch>` where the histories allow it, then use a
   regular push. If the remote has advanced, reconcile its changes locally
   and rerun affected checks before retrying. Record test outcomes and run IDs
   alongside the change.
