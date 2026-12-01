# Dashbot project instructions

- Read [the specification](docs/SPEC.md) for the observation and action limits
  and [the development plan](docs/development-plan.md) for milestone evidence.
- Keep browser or window control in `envs/`, image interpretation in `vision.py`,
  decisions in `agents/` and outcome reporting in `evaluation.py`. Use the
  existing `Game` interface when changing a controller.
- Use the checkout's physical `.venv`. Run the relevant tests and name any
  unverified live behavior in the handoff. The local suite is
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
- Keep code, identifiers, technical comments and commits in English. Use
  synthetic fixtures in Git. Keep captured game frames, videos, reports,
  datasets and model weights in the project's external run storage.
- Apply the user's storage and cost instructions to experiments. For a
  retained run, record the source revision, configuration, artifact paths and
  hashes in the run manifest.
- Use focused commits and check the intended branch and destination before
  publishing. Follow [the contribution workflow](CONTRIBUTING.md).
