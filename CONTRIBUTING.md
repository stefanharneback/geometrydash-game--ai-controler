# Contributing

## Agent instructions

Open the repository root in your coding agent. [AGENTS.md](AGENTS.md)
contains the shared instructions. [CLAUDE.md](CLAUDE.md) imports them for
Claude Code. Use [status](docs/STATUS.md) to resume work and the
[runbook](docs/RUNBOOK.md) for short commands and saved Steam examples.
Set up personal agent settings and sign-ins on each machine.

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

## Review before publication

1. Compare the change with the intended behavior in [the specification](docs/SPEC.md).
   Inspect the diff and run relevant synthetic tests. Check a nearby case
   where the decision should stay the same.
2. For controller or vision changes, use [archived decisions](docs/RUNBOOK.md#offline-checks)
   when available. Compare live attempts on the affected level with the
   reference levels. Check the completion frames and every failed attempt.
   Record skipped checks and differences in settings or timing.
3. Before publication, review the entire outgoing range and the full test
   summary. For a second review, give the reviewer the exact base and head,
   expected behavior, acceptance criteria, commands and run IDs. Resolve
   findings, then repeat the affected checks. The current workflow runs on
   push or manual dispatch. Independent review is a separate manual step.
4. Update [status](docs/STATUS.md) at handoff with the verified code
   revision, evidence, remaining risks and a single next action. Use
   [the development plan](docs/development-plan.md) for durable milestones.

## Commit and push

Finish every change with these steps. They apply to coding agents as well.
The [runbook](docs/RUNBOOK.md#commit-and-push) has the commands.

1. Commit locally when the relevant checks pass. No separate request is
   needed. If a live check is blocked, commit anyway and name the missing
   check in [status](docs/STATUS.md). Leave unrelated work unstaged and
   mention it at handoff.
2. Give each commit one reviewable purpose. Keep a behavior change with the
   regression test and usage change it needs. Keep independent research notes
   or tool changes in their own commits. Prefer a working, testable revision
   at each step.
3. Stage named paths or selected hunks. Inspect `git diff --cached` and
   `git diff --cached --check`. Confirm that run artifacts and unrelated work
   are outside the staged diff. Use an English imperative subject that names
   the change.
4. Push `main` to `origin` without asking at suitable points: after a
   verified change or a group of related commits, and before a handoff. The
   repository owner gave this standing approval on 17 December 2026. Check
   `git status --short --branch` and the configured remote destination, fetch
   the target branch and inspect the outgoing commits, for example
   `git log --oneline origin/main..HEAD`. Push when all of these hold:
   - Each outgoing commit passes the unit suite, and the relevant
     [offline checks](docs/RUNBOOK.md#offline-checks) pass at the head.
   - [Status](docs/STATUS.md) describes the pushed code with its live
     results, known failures and missing checks.
   - The whole range is free of captured game material, credentials and
     personal data. The repository is public.
   - The push is a fast-forward.
5. Ask the repository owner first about a force push, a rewrite of published
   commits, another remote, a new public branch, tag or release, and code
   that plays a reference level worse than the published version.
6. Advance `main` to the tested commits when they are ready to sync. Use
   `git merge --ff-only <branch>` where the histories allow it, then use a
   regular push. If the remote has advanced, reconcile its changes locally
   and rerun affected checks before retrying. Record test outcomes and run IDs
   alongside the change.
7. After the push, confirm that the branch is in sync and that the
   [test workflow](.github/workflows/test.yml) passes for the pushed commit.
   Correct a failure in a new commit.

## Hand off to another client

Open the same checkout to share local changes. For a different machine,
verify that the selected branch contains the intended commits, set up
its own `.venv` and make the required external run folders available.
Use `git status --short --branch` and `git log -1 --oneline` at both ends.
Share the run IDs and location of any evidence the other client will need.
