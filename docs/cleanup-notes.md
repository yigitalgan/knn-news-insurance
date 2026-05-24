# Cleanup Notes

This repository was prepared for public GitHub presentation.

## Changes Made

- Removed notebook outputs to keep repository size small and avoid committing stale results.
- Renamed files to descriptive portfolio-style names.
- Moved the notebook to `notebooks/`.
- Moved the Python script to `src/`.
- Replaced local dataset paths with portable paths under `data/`.
- Added clear `FileNotFoundError` messages for missing datasets.
- Redirected generated figures to the `outputs/` directory.
- Added `.gitignore` to prevent datasets, generated outputs, caches, and environment files from being committed.
- Excluded the assignment PDF and datasets from the repository.
- Removed course staff names from the notebook/script headings.
- Fixed a Python string-formatting issue in the exported `.py` file.

## Dataset Policy

Do not commit the datasets to the repository. Keep them locally under `data/` when running the project.
