# Demo Script — Grade Change Intelligence (3–4 minutes)

> **Audience:** Hackathon judges  
> **Goal:** Show a complete AI decision-support loop for paper-machine grade transitions  
> **Pre-requisite:** `streamlit run app.py` is running on `http://localhost:8501`

---

## 1. Overview (30 sec)

Open the **Home** page.

**Say:**
> "This system predicts off-spec risk during paper machine grade changes —
> the single highest waste-generating event in a paper mill.
> We built it with XGBoost, SHAP explainability, correlation discovery,
> and human-in-the-loop feedback — all on a physics-based synthetic dataset
> that mirrors real QCS dynamics."

**Point out:**
- Classifier F1 (98.3%) and AUC (0.998)
- 300 episodes, 68 features, 50/50 success-failure split
- Three navigation cards

---

## 2. Select a Failure Episode (15 sec)

Navigate to **Live Monitor** in the sidebar.

- Use the **Episode Selection** dropdown
- Pick an episode marked **❌** (e.g. `EP_003`)
- Note the sidebar info: failure mode, max deviation, stabilization time

---

## 3. Show Risk Escalation (45 sec)

- Drag the **Playback Position** slider from left to right
- Watch the **Risk Gauge** climb from green → yellow → red
- The **BW Trajectory** chart shows basis weight diverging from the spec band
- The **KPI mini-cards** flash red when deviation exceeds threshold

**Say:**
> "The system detects risk escalation 5 minutes before off-spec occurs.
> Watch the gauge go from nominal to critical as the ramp destabilizes."

---

## 4. Explain SHAP Root Cause (30 sec)

When risk > 40%, the **Early Warning** banner appears automatically.

- The **SHAP bar chart** shows which features drive the risk
- Red bars push toward off-spec, green bars stabilize
- Point out the top contributor (e.g. "Stock Flow rate-of-change is the primary driver")

**Say:**
> "This isn't a black box. SHAP TreeExplainer decomposes the risk
> into individual feature contributions, so the operator sees
> *why* the system thinks there's a problem."

---

## 5. Show Recommendation (30 sec)

Below the SHAP chart, the **Recommended Action** card appears.

- Shows the manipulated variable to adjust (e.g. "Decrease Stock Flow")
- Current → Suggested value with percentage change
- Confidence score and source tags (SHAP, RECIPE VALIDATED)

**Say:**
> "The recommendation engine fuses SHAP attribution with recipe limits
> to suggest a safe, actionable setpoint adjustment."

---

## 6. Accept/Reject (15 sec)

- Click **✅ Accept** — see the success toast and sidebar counter update
- Navigate to the **Recommendations** page for the full card view
- Click **❌ Reject** on another recommendation
- Mention that feedback is logged to CSV for future model improvement

**Say:**
> "Every recommendation gets a human decision. Accept/reject feedback
> is persisted and can be used for online learning in production."

---

## 7. Correlation Discovery (30 sec)

Navigate to **Correlations**.

- The **heatmap** shows Pearson correlations between all process variables
- **Novel correlations** (right panel) highlight relationships not in the standard QCS control model
- Scroll to the **Global Feature Importance** bar chart
- Scroll to the **Granger Causality** table — shows time-lagged causal relationships

**Say:**
> "Beyond prediction, the system discovers hidden process relationships.
> These are derived from synthetic telemetry and would need validation
> on real mill data, but they demonstrate the discovery capability."

---

## 8. Wrap Up (15 sec)

**Say:**
> "To summarize: this system predicts off-spec risk 5 minutes ahead
> with 98% F1, explains root causes via SHAP, recommends safe setpoint
> adjustments, and learns from operator feedback.
> Built on physics-inspired synthetic data, ready to plug into
> real Honeywell QCS telemetry."

---

## If Asked…

| Question | Answer |
|----------|--------|
| "Is this real mill data?" | No — physics-based synthetic data. The generator models first-order lag dynamics, S-curve ramps, and 6 realistic failure modes. |
| "Why XGBoost, not deep learning?" | Tabular features + SHAP explainability + 24-hour build constraint. XGBoost is the industrial standard for structured data. |
| "How would this deploy?" | Connect to real-time QCS OPC-UA data feed, retrain on historical mill data, serve predictions via REST API behind the Streamlit dashboard. |
| "What about the regressor R²?" | R² = 0.977 on synthetic data. We expect this to decrease on real data. The classifier is the primary decision driver. |
