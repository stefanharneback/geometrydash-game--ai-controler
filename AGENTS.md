# Dashbot project instructions

- Start with [current status](docs/STATUS.md) and `git status --short --branch`.
  Follow the user's task. Use the next item on the status page for a general
  request to continue. Read the relevant [runbook](docs/RUNBOOK.md) section.
- For routine work in Codex or Claude Code, start with a small model or low
  effort when available. Run checks locally, inspect the short summary and
  open only the relevant tests, code and frames. Use deeper reasoning when
  evidence conflicts or a change spans several subsystems.
- Follow [the player specification](docs/SPEC.md). Use rendered pixels,
  previous controls and timing. Keep recorded frame numbers in offline tests.
- Keep browser or window control in `envs/`, image interpretation in `vision.py`,
  decisions in `agents/` and outcome reporting in `evaluation.py`. Use the
  existing `Game` interface when changing a controller.
- Use this checkout's physical `.venv`. Reproduce one failure, test one
  hypothesis and run the relevant regression checks. Verify gameplay changes
  live when in scope. Count all attempts and check the visible completion image.
- Keep code, identifiers, technical comments and commits in English. Use
  synthetic fixtures in Git. Keep captured game frames, videos, reports,
  datasets and model weights in the project's external run storage.
- Apply the user's storage and cost instructions to experiments. For a
  retained run, record the source revision, configuration, artifact paths and
  hashes in the run manifest.
- Review each change as described in
  [review before publication](CONTRIBUTING.md#review-before-publication).
- Finish it with [commit and push](CONTRIBUTING.md#commit-and-push). Commit
  locally when the relevant checks pass, without waiting for a separate
  request. Then review the outgoing commits and ask the repository owner to
  approve the push, unless the task already includes it.
- At handoff, refresh [status](docs/STATUS.md) with the tested revision,
  run IDs, outcomes, remaining gaps and one next action.
