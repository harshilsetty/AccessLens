## Summary

<!-- Briefly describe what changed and why. -->

## Type of Change

- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] New feature (non-breaking capability or enhancement)
- [ ] Performance / GPU / concurrency optimization
- [ ] Documentation / CI / packaging update

## Verification Checklist

- [ ] `python -m compileall -q src dashboard.py tests` passed
- [ ] `pytest -v` passed with zero skipped or failing tests
- [ ] No hardcoded secrets, credentials, or local user paths added
- [ ] Relative-depth disclaimer & safety boundaries preserved
- [ ] Updated relevant docs (`README.md`, `docs/`, `CHANGELOG.md`) if applicable
