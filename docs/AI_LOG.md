# AI Assistance Audit Log

This log records every AI tool used during development and every genuine mistake (flawed logic, wrong assumption, or bug) made by an AI assistant, how it was discovered, and how it was fixed. No fabricated entries are permitted.

## AI Tools Used
- Google Antigravity (coding assistant)

## Recorded Mistakes & Fixes

### 1. Unnecessary `matplotlib` stack in core `requirements.lock` slowed cold Docker build past 3 minutes
- **What went wrong**: In Phase 1, I added `matplotlib` (which pulled in 7 transitive dependencies: `pillow`, `fonttools`, `kiwisolver`, `contourpy`, `pyparsing`, `cycler`, and `narwhals`) into the core `requirements.lock` for `make run`, even though Section 4 did not require `matplotlib` and calibration plots can be emitted as pure-Python SVG/HTML without extra dependencies.
- **How it was found**: During the Phase 1 clean build timing (`time make run`), the build took `4m10.370s` (>3 minute target). Inspecting the per-step Docker build log showed `pip install` took `171.8s`, of which the `matplotlib` stack accounted for ~25.7 MB (~36s download plus install/image export overhead).
- **How it was fixed**: Removed `matplotlib` and its 7 transitive dependencies from core `requirements.lock` and `pyproject.toml` core dependencies, moving optional visualization/UI packages (`streamlit`, `matplotlib`) into a separate pinned `requirements-ui.lock` used only by `make ui`.
