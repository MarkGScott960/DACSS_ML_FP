# Speaking notes: five-minute talk

Hard limit 5:00. Finish by **4:05**. Glance, look up, talk.

---

## 1. Title | off by 0:15

- Hi, I'm Mark Scott
- "A feeling is not a forecast"
- **Question:** can warning signs tell us *which* democracies will slide, *before* it happens?

---

## 2. The data | off by 1:03

- **V-Dem:** thousands of experts, every country, every year, back to 1789
- **EDI** = one 0-1 democracy score
- **Point at the grey column:**
  - Sweden, Poland, U.S. all 0.84-0.88
  - Two of them start backsliding the next year
  - Score level can't tell them apart, so the model sees **only warning signs**
- Rare event: **3% positives**
- Tuned 1970-2004, rolling-origin (never sees the future)
- Tested **once** on 2005-2024

---

## 3. My Primary Hypothesis | off by 1:58

- **Bet:** warning signs beat the **Lazy Forecaster**
- **Lazy Forecaster:**
  - Liberal or electoral democracy?
  - Score up, flat or down over 3 years?
  - Predicts the historical rate for that group
- **Paxton:** fascism moves through stages. Early ones:
  - Deepening polarization
  - Unpunished political violence
  - Elites working *with* the movement, not containing it
- *(If behind, skip)* Eight groups of V-Dem indicators; must win on ranking **and** probabilities, at both horizons

---

## 4. Ranks suspects, barely | off by 2:28

- **H1 not supported**
- **Right panel (ranking):**
  - 1 year: better, but barely (low end **0.003**)
  - 2 years: edge gone
- **Left panel (probabilities):** no better at either horizon
- **Line:** "A watch list, not exact probabilities"

---

## 5. Decline predicts decline | off by 3:08

- **Orange** = one variable: how fast the score is already falling
  - Edges out warning signs at 1 year, and for breakdown at every horizon
  - Intervals overlap: say so
- **Right panel = breakdown:** falls into autocracy outright
- *(If behind, skip)* **Green** = warning signs + trend, beats warning signs alone everywhere
- **Line:** "Once a slide has started, the slide is its own best predictor"

---

## 6. GRU peaked in rehearsal | off by 3:35

- Tuning: **GRU beat everything**
- Locked test: GRU **last** at both horizons
- Ridge mid-pack; **XGBoost and CatBoost** rose
- About **17 positives** in tuning can't crown a champion among 11 models
- **Line:** "That is what a locked test is for"

---

## 7. Takeaway | off by 4:03

- Warning signs **pick suspects**, don't beat base rates on probability
- Strongest signal: **a slide already under way**
- Also did: interwar hindcast, present-day risk map, weakest where attention is lowest
- **Next:** publish dated forecasts before V-Dem's next release
- **"Thank you."**

---

## Quick answers (Q&A)

- **Why ridge?** Pre-registered one model; best at catching a planted signal in the power simulation
- **Which model won?** XGBoost (1 yr), CatBoost (2 yr), exploratory only
- **Is the U.S. label yours?** No, V-Dem's ERT episode coding, same rule for every country
- **No GDP/inflation?** V-Dem macro series end before 2020; first on the post-course list
- **Why not oversample?** Distorts probabilities; tuned on log loss
- **Why not k-fold?** It would train on future years
- **Why PR-AUC?** With 3% positives, ROC flatters the model
- **Lazy Forecaster exactly?** Base rate by regime subtype x 3-year EDI trend terciles
