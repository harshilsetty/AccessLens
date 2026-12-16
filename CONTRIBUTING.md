# Contributing to AccessLens

Thank you for contributing to **AccessLens**! Please follow these guidelines to keep the codebase reliable, fast, and well-tested.

---

## Development Setup

1. Clone the repository and create a Python `3.11+` virtual environment:
   ```powershell
   git clone https://github.com/harshilsetty/AccessLens.git
   cd AccessLens
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Install the package in editable mode (optional):
   ```powershell
   pip install -e ".[dev]"
   ```

---

## Coding & Safety Standards

- **Maintain Dual-Import Safety**: Modules in `src/` must support both package imports (`from src.module import ...`) and script imports (`sys.path.insert(0, 'src'); from module import ...`). Always preserve `src.utils` fallback resolution so third-party caches (`.cache/MiDaS`) cannot shadow internal modules.
- **No Uncalibrated Distance Claims**: AccessLens uses relative inverse-depth ranks from MiDaS, never calibrated metres. All docs, UI strings, and alerts must preserve this distinction.
- **Concurrency Hygiene**: Guard shared state with `threading.RLock` / `Condition`, and ensure background threads honor `stop_event` promptly without leaking processes or sockets.

---

## Verification Checklist Before Opening a PR

Run both checks from the repository root and confirm **0 errors** and **100% test pass rate**:

```powershell
.\.venv\Scripts\python.exe -m compileall -q src dashboard.py tests
.\.venv\Scripts\python.exe -m pytest -v
```

Use [Conventional Commits](https://www.conventionalcommits.org/) for commit titles (e.g., `feat:`, `fix:`, `docs:`, `perf:`, `test:`).
