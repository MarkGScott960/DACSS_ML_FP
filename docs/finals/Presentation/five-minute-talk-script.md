# Five-minute talk: speaker script

Deck: `five-minute-talk.qmd`. Hard limit 5:00; target finish 4:05. Paced at about 140 words per minute, with a beat on each figure.

**Clock** is the time on the shot clock when you should be advancing *off* that slide. If you are more than 15 seconds behind at any mark, skip the sentence marked *(cut if behind)* on the next slide.

| # | Slide | Advance at |
|---|---|---|
| 1 | Title | 0:15 |
| 2 | The data | 1:03 |
| 3 | My Primary Hypothesis | 1:58 |
| 4 | Ranks suspects, barely; misses on probabilities | 2:28 |
| 5 | The best predictor of decline is decline | 3:08 |
| 6 | The neural network peaked in rehearsal | 3:35 |
| 7 | The takeaway | 4:03 |

---

## 1. Title | advance at 0:15

Hi, I'm Mark Scott. Everyone has a feeling about whether democracy is in trouble, but a feeling is not a forecast. My project asks whether the warning signs political scientists point to can tell us which democracies will start sliding, before it happens.

## 2. The data | advance at 1:03

To test that, you have to measure democracy, and V-Dem does. Thousands of country experts score every country, every year, back to 1789, on hundreds of indicators. Its Electoral Democracy Index, the EDI, rolls those into one zero-to-one score. Look at the grey column: Sweden, Poland and the United States all sit between 0.84 and 0.88, yet two of them start backsliding the next year. The level of the score alone cannot tell them apart, so the model sees only the warning signs. It is a rare-event classifier: three percent positives, tuned on 1970 to 2004 with rolling-origin folds so it never sees the future, and tested once on 2005 to 2024.

## 3. My Primary Hypothesis | advance at 1:58

My bet was that a model that sees only the warning signs beats the Lazy Forecaster. The Lazy Forecaster looks at two things: whether a country is a liberal or an electoral democracy, and whether its score went up, stayed flat or fell over the last three years. Then it predicts the historical rate for that group.

The warning signs come from Paxton, who treats fascism as a process that moves through stages. Its early stages show up as deepening polarization, political violence that goes unpunished, and established elites choosing to work with an anti-democratic movement instead of containing it. *(cut if behind)* I turned those into eight groups of V-Dem indicators. To pass, the model had to win on ranking and on probability accuracy, at both horizons.

## 4. Ranks suspects, barely; misses on probabilities | advance at 2:28

H1 is not supported. On the right, the warning-sign model ranks future cases better than the Lazy Forecaster at one year, but only just: the interval's lower end is 0.003. At two years, the edge disappears. On the left, its probabilities are no better than the Lazy Forecaster's at either horizon. Usable for a watch list, not for exact probabilities.

## 5. The best predictor of decline is decline | advance at 3:08

Orange is a single variable: how fast the democracy score is already falling. Its point estimate edges out the warning-sign model one year out, and for breakdowns at every horizon, though the intervals overlap. Breakdown, on the right, is the rarer and worse outcome: a democracy that falls into autocracy outright. *(cut if behind)* Green adds the score's trend to the warning signs and comes out ahead of warning signs alone everywhere, most clearly one year out. Once a slide has started, the slide is its own best predictor.

## 6. The neural network peaked in rehearsal | advance at 3:35

In the tuning years, the GRU beat everything. On the locked test it came last at both horizons, while ridge stayed mid-pack and the boosted trees rose. Seventeen positive cases in the tuning years cannot crown a champion among eleven model types; they mostly crown noise. That is what a locked test is for.

## 7. The takeaway | advance at 4:03

So: warning signs pick suspects, but they do not beat base rates on probability, and the strongest signal is a slide already under way. The project also hindcast the interwar years, mapped present-day risk, and found the models weakest exactly where outside attention is lowest. Next, I am publishing dated forecasts before V-Dem's next release, so the next test is clean. Thank you.

---

## Backup for questions (not read aloud)

**Why ridge was the confirmatory model.** I pre-registered one model to avoid splitting my error rate across several. Ridge was chosen because, in a power simulation run before seeing any real outcomes, it detected a planted signal more reliably than the elastic net, and it stays stable with few events.

**How the slide-5 numbers were made.** Every model was refit each year of the test period, using only data available that year and hyperparameters frozen from tuning. The 2005-2024 forecasts are scored by PR-AUC divided by the base rate. The intervals come from a bootstrap that resamples whole countries, 2,000 times, because a country's years are not independent.

**"So which model won?"** On the locked test, XGBoost ranked first at one year and CatBoost at two years by log loss. That is exploratory: the comparison was not pre-registered, and slide 6 is the reason not to crown the locked-test winner either.

**"Is the U.S. label your call?"** No. Episode status comes from V-Dem's Episodes of Regime Transformation coding, applied the same way to every country.

**"Why no GDP or inflation?"** Every macroeconomic series in V-Dem v16 ends before 2020, so none covers the locked window. The test was already scored, so adding them now would not be a clean test. It is the first item on the post-course list.

**The Lazy Forecaster, precisely.** The historical base rate within bins of regime subtype (liberal vs electoral democracy) crossed with the 3-year EDI trend, in terciles fixed on development data.
