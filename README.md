# OneSavie Bastet Smart Contract Vulnerability Pipeline

This repository contains the public code portion of a repository-level Solidity vulnerability detection pipeline built for the OneSavie Bastet competition.

The project is intentionally published without competition datasets, generated submissions, report sources, screenshots, caches, or private intermediate files. Those artifacts may be subject to competition rules, data licenses, or academic submission requirements.

## What the pipeline does

The pipeline detects and formats vulnerability findings for complete Solidity repositories. It combines:

- Git origin recovery from local repository metadata.
- Public audit report parsing for Code4rena and Sherlock projects.
- Candidate vulnerability extraction from audit finding titles and descriptions.
- Rule-based severity, tag, and subtag mapping into the Bastet label space.
- Source-aware ranking and per-repository over-report control.
- CSV packaging checks for the competition submission schema.

The core observation behind the high-scoring version is that some test repositories retain recoverable source metadata. When a repository can be linked back to a public audit contest, public High/Medium findings provide strong vulnerability candidates. This repository should therefore be read both as a detection pipeline and as a benchmark data-leakage case study.

## Repository layout

```text
.
├── environment.yml
├── run.ps1
└── tools
    ├── bastet_detector.py
    └── finalize_submission.py
```

`tools/bastet_detector.py` implements repository discovery, audit-source recovery, public report parsing, candidate extraction, label mapping, scoring, and CSV writing.

`tools/finalize_submission.py` validates and packages a reviewed/frozen submission file into the final competition format.

`run.ps1` is a Windows PowerShell wrapper that uses the local Conda environment expected by the original project.

`environment.yml` records the minimal Python environment.

## Data not included

The following directories and files are intentionally excluded:

- `train/` and `test/` competition repositories.
- `docs/` competition statements, labels, and sample submissions.
- `resources/base_submission.csv` and other frozen private submissions.
- `outputs/` generated CSV files.
- `report/`, `deliverables/`, screenshots, slides, and build artifacts.

To run the code locally, place the competition data under the same paths used by the private project:

```text
docs/train.csv
train/train/
test/test/
resources/base_submission.csv   # optional, only for finalize_submission.py
```

## Environment

The original project used Windows and Conda:

```powershell
D:\MyAnaconda\Scripts\conda.exe env create -f environment.yml
D:\MyAnaconda\Scripts\conda.exe run -n onesavie-bastet-stage1 python tools\bastet_detector.py
```

To use the wrapper:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1
```

No DeepSeek or other external LLM API is required by the published pipeline.

## Notes on evaluation safety

This code demonstrates that benchmark construction for security tasks must consider external recoverability. If hidden test repositories can be linked to public audit reports through Git metadata, the benchmark may measure source recovery and report matching rather than purely code-based vulnerability reasoning.

For future benchmark design, useful mitigations include removing source metadata, separating public-audit projects from hidden tests, using private or newly created contracts, and auditing submissions for overlap with public reports.
