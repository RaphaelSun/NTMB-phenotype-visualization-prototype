# Streamlit Prototype V2

This directory contains a concise manuscript-support Streamlit prototype for the `Critical Care` phenotype paper.

## Included modules

- `1. Full 16-variable phenotype + score risk`: nearest-centroid full phenotype assignment using all 16 D0 variables, followed by manually entered `APACHE II`, `SOFA`, or `SOFA-2` score-combined 28-day ICU death risk display
- `2. Simplified bedside decision tree`: simplified bedside phenotype approximation using `INR`, `APTT`, `Cr`, and `Lactate`, with bedside-pattern output, validation-risk visualization, and decision-path explanation
- `3. Model Notes`: model provenance, key thresholds, benchmark context, and parameter display

## Files

- `app.py`: Streamlit entry point
- `full_phenotype_model.json`: derivation preprocessing parameters and standardized centroids for the full 16-variable k-means phenotype
- `bedside_tree_aptt.json`: APTT-replacement bedside tree structure and thresholds from Figure 5 data products
- `risk_models_by_score.json`: full-fit score-combined logistic model parameters for `Phenotype + APACHE II`, `Phenotype + SOFA`, and `Phenotype + SOFA-2`
- `demo_cases_full16.csv`: three real derivation-cohort examples for the full 16-variable workflow
- `demo_cases_bedside.csv`: three real derivation-cohort examples for the simplified bedside workflow
- `validation_outcomes.csv`: prospective validation raw event rates and notes for the simplified phenotype approximation
- `benchmark_models.csv`: benchmark summary table for the common complete-case subset
- `app_metadata.json`: small app-level metadata block used for labels and notes
- `requirements.txt`: Python dependencies for Streamlit Community Cloud

## Run

```bash
python3 -m streamlit run /Users/sunyuyang/Desktop/xjtu/Project/Critical\ Care/outputs/module8_manuscript_package/streamlit_app/app.py
```

## Notes

- This is a research-facing prototype for manuscript support and demo use.
- It is explicitly **not** intended for stand-alone clinical decision-making.
- V2 remains intentionally light: local parameter files, no backend service, and minimal dependencies beyond `streamlit` and `pandas`.
