## Interpretation

**1. A3's answer: continuation offsets roughly 15–30% of gross obsolescence.** This is measured, not modeled. Constant-hazard rates give 29% (the upper end); capped follow-up, Kaplan–Meier medians and RMST give 14–27% (see the estimator table).

- A single model's frontier position is lost at **3.15/yr**.
- The lab's position, where its own successors keep it on top, is lost at **2.25/yr**. That is effective obsolescence.
- With constant hazards the offset is **29% [20%, 37%]** in a benchmark-cluster bootstrap. Paper 1's nine benchmarks give the same point estimate (29%, CI [11%, 51%]).
- A frontier model is therefore worth somewhat more than its direct harvest. With mid g, holding the frontier for a year is worth 0.092× annual base gross profit with continuation, against 0.070× without.

**2. The offset varies by lab.** OpenAI's and Anthropic's successors extend their frontier positions by 34–36%. Google DeepMind's add almost nothing (5%), so its frontier models are typically overtaken by a rival before its own next model arrives.

**3. What the measured offset contains.** It includes *every* reason a lab's next model keeps it on top: private compounding (λ_own), release cadence, talent, brand and data. It doesn't separate λ_own's share. Prompt 2's bias-corrected λ_own of 0.18, below λ_rival's 0.32, suggests compounding is only part of it.

**4. Why there is no model-based decomposition.** The appendix shows that the two-lab simulation under paper 1's law of motion gives a lead half-life anywhere from 0.3 to 5 years, depending only on paper 1's arbitrary capability normalization. A model-based offset is therefore not identified.

Two earlier versions of this prompt reported model-based numbers:
- **−19%**, from a discrete lead map inconsistent with the law of motion;
- **+62%**, from that normalization plus double-counting the lab-level δ.

Each was caught by an independent critic (`review_log.md`). Neither should be cited.

**5. Caveats.**
- (i) These are benchmark frontier positions, not revenue. A lab can lose the top benchmark score and keep customers.
- (ii) Spells are censored at each benchmark's last release, and 56-benchmark coverage leans toward 2024–26.
- (iii) The premium-value table uses the price-capability gradient from 2023–24 data.
