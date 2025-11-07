# Insurance Policy Intelligence Dashboard (Streamlit)

A no-folder, single-layer app for Streamlit Cloud.

## Files
- `app.py` — main Streamlit app
- `Insurance.csv` — sample dataset (place your real dataset here with the same name)
- `requirements.txt` — minimal deps (no version pins)

## Deploy (Streamlit Cloud)
1. Push these files to a GitHub repo (root level).
2. On Streamlit Cloud, select the repo and set **Main file path** to `app.py`.
3. Deploy.

## Notes
- Filters: Job Role (PI_OCCUPATION) multiselect and a numeric slider on a chosen metric.
- 5 charts include: normalized status by occupation, sum assured box plot, claim reason heatmap, Sankey flow, and feature importances.
- Models tab: Decision Tree, Random Forest, Gradient Boosting — accuracy, confusion matrices, feature importances, and classification reports.
- Predict tab: upload a CSV and download predictions with labels.
