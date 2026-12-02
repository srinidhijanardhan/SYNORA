# SYNORA — Frozen Phase 5 Model Weights & Preprocessing Artifacts Distribution Plan

Model weight checkpoints (`.pt`) and serialized scikit-learn preprocessors (`.pkl`) are intentionally **excluded from normal Git commits** to keep repository clone size lean and avoid binary/pickle bloat in Git history.

---

## 1. Required Excluded Artifacts

| Artifact | Path When Installed Locally | Size (Bytes) | Verified SHA-256 Digest |
| :--- | :--- | ---: | :--- |
| Scalogram CNN Weights | `CardioWave_Phase5_Transfer/models/scalograms_best.pt` | `45,959,791` (`43.83 MiB`) | `a07ac7db13129d71ccc7e19accc9feb4772df00a36fb84f421bc439aa5575ddc` |
| Phasogram CNN Weights | `CardioWave_Phase5_Transfer/models/phasograms_best.pt` | `45,959,791` (`43.83 MiB`) | `bd647d6ce93a274b676fa3093169815458e6027135f89af916932094383803f6` |
| Per-Lead `StandardScaler` | `CardioWave_Phase5_Transfer/preprocessing/scaler.pkl` | `738` | `f2eeac3a7387950ced9788a7719e7b747e0c7f908d2a0d6f1fd225bec2648fb5` |
| Label Encoder | `CardioWave_Phase5_Transfer/preprocessing/label_encoder.pkl` | `360` | `1deb2b57d957f6a9de6eb6fb987ac1438b9f902b7ed8f8930d48b6aad7c6bf44` |
| Preprocessing Metadata | `CardioWave_Phase5_Transfer/preprocessing/metadata.pkl` | `546` | `415a9284a05af530b4decfe5e9a6346116944e748fa229c46864d816865b50e2` |

---

## 2. Recommended Distribution Channels

1. **Primary Channel — GitHub Releases (`v0.1.0-phase5-artifacts`):**
   Attach a compressed release bundle (`synora-phase5-artifacts-v0.1.0.tar.gz`) or individual checksummed files to the GitHub Release page on `https://github.com/srinidhijanardhan/SYNORA/releases`, keeping them outside Git history.
2. **Archival Mirror (Optional Academic Research DOI):**
   Upload the same frozen files to Zenodo or Hugging Face Hub under research-use metadata once upstream licensing & dataset terms are confirmed.

---

## 3. Integrity Verification After Download

Once placed into `CardioWave_Phase5_Transfer/`, verify exact cryptographic match before starting the FastAPI backend:

```bash
python -c "import json, hashlib, pathlib; d = json.loads(pathlib.Path('CardioWave-AI/docs/qa_research_hashes_before.json').read_text()); targets = ['CardioWave_Phase5_Transfer/models/scalograms_best.pt', 'CardioWave_Phase5_Transfer/models/phasograms_best.pt', 'CardioWave_Phase5_Transfer/preprocessing/scaler.pkl', 'CardioWave_Phase5_Transfer/preprocessing/label_encoder.pkl', 'CardioWave_Phase5_Transfer/preprocessing/metadata.pkl']; [print(t, hashlib.sha256(pathlib.Path(t).read_bytes()).hexdigest() == d['files'][t]['sha256']) for t in targets]"
```

*(Note: Live inference requires `models.py` (`CWT2DCNN`) and `generate_cwt.py` (`CWTGenerator`), whose upstream `kagozi/MultiModal-EC` redistribution licensing must be confirmed or replaced with a clean-room implementation before public redistribution.)*
