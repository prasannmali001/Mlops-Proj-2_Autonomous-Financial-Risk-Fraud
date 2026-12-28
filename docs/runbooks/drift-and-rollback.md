# Incident Response Runbook — Autonomous Fraud Detection Platform

This runbook defines rapid triage and recovery procedures for on-call MLOps/SRE engineers.

---

## Incident 1: Severe Data Drift Alert (`PSI > 0.20` / `Drifted Share >= 30%`)
**Symptoms:** `monitoring_pipeline.py` flags `SEVERE DRIFT ALERT!` or Grafana shows sudden jump in `Fraud Rejection Rate (%)` above 20%.

**Triage & Resolution:**
1. **Inspect Report:** Open the latest `artifacts/<timestamp>/drift_monitoring/drift_report.html` and `drift_report.json` to identify drifted features (e.g., seasonal `amount` spike during festive sales).
2. **Verify Data Contract:** Confirm upstream payment gateway did not change currency units or schema (`config/schema.yaml`).
3. **Trigger Controlled Retrain:**
   ```bash
   python src/fraud_mlops/pipelines/monitoring_pipeline.py --auto-retrain
