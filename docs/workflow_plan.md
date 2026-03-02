# Workflow Plan

1. Data Collection
- Collect internal + public sources
- Maintain source registry and license notes

2. Data Preparation
- Run `python app.py prepare`
- Check `artifacts/reports/data_summary.json`

3. Baseline Training
- Run `python app.py train`
- Confirm checkpoint at `artifacts/checkpoints/aurora_best/`

4. Evaluation
- Run `python app.py eval`
- Review `artifacts/reports/eval_metrics.json`

5. Optimization
- Run `python app.py optimize`
- Review `artifacts/reports/optimization_results.json`

6. Deployment
- API: `python app.py serve --reload`
- CLI: `python app.py chat`
