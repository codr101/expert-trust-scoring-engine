# Knowledge integrity & expert verification

## Problem

Assume identity is already verified. The open problem is whether someone actually has the depth they claim—especially when resumes and screening answers can be polished with generative tools. Useful features separate specific, checkable claims from fluent but empty narrative.

## Feature engineering

**Profile history (deltas vs. steady growth)**  
Rubber-band edits: big title or keyword upgrades that appear and disappear around hiring cycles, more like profile SEO than a coherent story. Skill bursts that track wording from job posts instead of project timing. Senior titles without a matching widening of scope in adjacent roles.

**Screening text**  
Grounding: concrete nouns (products, migrations, version eras, failure modes) vs. smooth generalities. Uniform structure across unrelated questions—similar length, rhythm, hedging—suggesting one voice or template rather than recall. Internal contradictions vs. employment dates, tool release dates, or earlier answers in the same flow.

**Public corroboration**  
Talks, commits, papers, patents vs. claimed expertise: useful as a tighter prior, not a verdict by itself.

Prefer a few strong, calibrated signals over dozens of weak ones.

## RL framing

**State**  
Normalized feature vector, plus flags for missing or conflicting evidence. Optionally summarize belief over depth (e.g. hands-on vs. adjacent).

**Actions**  
`CONTINUE_GATHER_INFO` (another question, snapshot, or corroboration task), `APPROVE`, `FLAG_FOR_REVIEW`, `REJECT`. Each action has a real ops cost.

**Reward**  
Reward correct reject/flag on fraud and correct approve on honest experts. Penalize mistakes asymmetrically: false reject (lost good supply) usually worse than false flag (review load). Charge a step cost on `CONTINUE` for analyst time and candidate friction. Small bonus for resolving correctly early when evidence is already enough.

**Labels**  
No perfect oracle. Combine (1) SME review on a sampled slice, (2) downstream weak labels from call quality, rework, complaints, (3) synthetic scenarios for pretrain/calibration—not as a replacement for human labels.

---

## Bonus: live multi-modal interview

**Signals**  
Video: reading-like eye movement vs. natural scanning; odd stillness or rehearsed posture; lip–audio mismatch if relevant. Audio: delay before answering vs. claimed familiarity; unnatural pause patterns; flat prosody where detail should show stress. Screen: tab switches, paste spikes, timing vs. answer start.

**RL**  
Maintain a belief state updated each timestep from fused modalities. Actions: `ALERT_REVIEWER`, `PROBE` (targeted follow-up), `NO_OP`. Train from logged sessions with coarse segment labels plus offline RL or imitation; keep humans in the loop for irreversible calls.

---
