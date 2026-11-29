# Contributing

Set up the Python environment and build the React workspace using the [README quick start](README.md#quick-start). Use a small, shareable text sample when reproducing a retrieval problem. The app reads its knowledge corpus from `docs/` by default, so keep contributor guides in `guides/`.

## Local checks

From the repository root, run the same checks as CI. The checks run without an API key.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m evals.retrieval
python scripts/validate_readme.py README.md --check-linked-docs
cd web
npm ci
npm run build
```

## Pull requests

Describe the change and include the commands you ran. For retrieval changes, include a sample question and the passage that should be found. For answer-generation changes, include a case where the documents contain the answer and one where they lack the requested information. Use synthetic or redistributable material in tests.

For a workspace change, record the user’s task and intended outcome first. Walk through the production build with a keyboard and a narrow viewport. Cover applicable loading, empty, error, and recovery states. Note whether answers came from a fixture or a live model, and refresh the README screenshot when it depicts a changed workflow. [Workspace review](guides/workspace-review.md)

Update the README or linked guides when the quick start, model settings, supported inputs, or data sent to OpenAI change. Link dated model claims to the provider’s documentation.

Use the [security reporting guidance](SECURITY.md) for sensitive findings.
