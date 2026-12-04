# Driving Intervention Analysis

Run from the project folder in Command Prompt or PowerShell

## 1. Set up Python

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Add your private inputs

- `data/raw/` holds the original simulator `.plt` files
- `data/clinical_assessment.csv` holds the REDCap assessment export (the clinician's scores & ratings)
- `data/mappings/redcap_mapping.csv` matches participant IDs to assessment record IDs

Set different paths in `config/settings.csv` if needed

## 3. Run pipeline

```bat
.venv\Scripts\python.exe run_project.py prepare
.venv\Scripts\python.exe run_project.py regression
.venv\Scripts\python.exe run_project.py anova
```

`prepare` → model table; `regression` → enabled experiments; `anova` → assessment comparisons across visits

To change what runs, just edit `config/experiments.csv`. The "Mixed Ridge" and "General Ridge" experiments are enabled by default

Results go in `outputs/runs/`

See the analysis guide in `docs/analysis_guide.md` for settings and output files
