# Which machine learning ideas are in, and why

An idea is in if it answers a question we have. It stays in if the numbers say so.

| Idea | Used for | Status |
|---|---|---|
| Gradient descent | Fitting the trust model, and LoRA tuning of Patram | In |
| Selective prediction with conformal risk control | Turning a budget such as "at most 1% of a page's values silently wrong" into a cut-off | In. Simulated on made-up data: the average stays within the budget |
| Linear probe on hidden states | Does Patram carry doubt that its words do not show? | In. Alone it accepts 43.7% at a budget of 1%, more than the token probability with 32.2%. Beside all the other signals it adds nothing we can show, 46.5% with it and 46.0% without |
| LoRA with erased and ruined pages mixed in | Better reading without losing "not there" | Not done, the time was too short |
| Two readings in two styles | A mistake that both styles share stays hidden, any other shows up as a difference | In, measured below |
| Lookalike check | Patram is asked whether a value is right, and then the same about a value with one character swapped for one that looks like it. If both sound good to it, its yes is worth little | In, measured below |
| Nearest neighbours, exact index (FAISS IndexFlatL2) | Is this page like the pages we were set up on? | In. Alone 30.9%, and the rest accept 46.3% without it |
| Variational autoencoder | The same question, learned from picture patches | Measured. Weak as an alarm, see below |
| IVF (Voronoi cells), HNSW, LSH | Faster nearest neighbours | Measured. Not needed at our size |
| Diffusion model to restore bad pictures | Cleaner print before reading | Out of the main path. It draws the strokes it thinks belong there, and a redrawn 3 can be an 8. If there is time, test it as a warning: does it raise confidence and silent errors together? |
| Searching across many documents (RAG) | Not our track. Every question here is about one page | Out |

## What we compare with

Every method judges the same values, those of Patram's first reading, and gets its own cut-off from the same calibrate pages for the same budget. "Token probability alone" is the best of three ways to take it, chosen on fit pages: the probability of the value's tokens on average. "Stated confidence alone" is the word Patram gives when it is asked how sure it is. It says "high" for most values, so token probability breaks ties, which helps this method. "Patram alone" accepts everything it reads.

## The promise, precisely

For each calibration page, take the share of its values that would be accepted and wrong at a given cut-off. This share can only grow when the cut-off drops. We take the lowest cut-off at which (sum of shares + 1) / (pages + 1) is still within the budget. Then the expected share on a new page is within the budget too, provided new pages are like the calibration pages. A 1% budget needs at least 99 calibration pages, 0.2% needs 499.

Receipts of one seller look alike and tend to go wrong together, so they are not independent draws. That is why there is a second, more careful cut-off, for which every seller of the calibration pages counts once, whatever the number of its receipts. `evaluate.py` prints both. The first is the main result, because it was planned that way before any page was read.

The proviso is the weak spot, which is why there is a leave-one-source-out table, a familiarity signal and three other data sets. On one of them, CORD, the promise is indeed broken.

## Autoencoder against one line of arithmetic

A small variational autoencoder was trained on patches from 390 real receipts and asked to tell damaged pages from ordinary ones. 0.5 is a coin toss, 1.0 is perfect, below 0.5 means it is fooled. 40 pages each.

| Damage | Autoencoder | Sharpness alone |
|---|---|---|
| Blur, strengths 1, 2, 4 | 0.33, 0.24, 0.10 | 0.85, 0.96, 0.99 |
| Low resolution, 1, 2, 4 | 0.38, 0.32, 0.19 | 0.74, 0.79, 0.93 |
| Photocopy, 1, 2, 4 | 0.61, 0.64, 0.68 | 0.03, 0.02, 0.00 |
| Dark, 1, 2, 4 | 0.58, 0.77, 1.00 | 0.84, 0.93, 0.97 |

Blurred pages are easier to redraw, so the autoencoder finds them more familiar, not less. Sharpness catches blur and darkness, and is wrong the other way on photocopies, where noise looks like detail. Neither is enough alone. Sharpness and contrast are already in the trust model.

## Exact or approximate search

Vectors from the same real pages, one processor thread.

| Index | 940 page vectors: finds the true 5 nearest | time a search | 72,596 patch vectors: finds the true 5 nearest | time a search |
|---|---|---|---|---|
| Exact (IndexFlatL2) | 100% | 16 µs | 100% | 3,209 µs |
| IVF, look in 1 cell | 43.7% | 2 µs | 63.0% | 30 µs |
| IVF, look in 8 cells | 95.6% | 12 µs | 94.9% | 51 µs |
| HNSW 32 | 99.9% | 29 µs | 93.5% | 79 µs |
| LSH 256 bits | 20.7% | 3 µs | 46.0% | 256 µs |

We search about a thousand pages, and reading one page takes seconds. Saving 14 microseconds is not worth missing neighbours. At a hundred thousand vectors IVF with 8 cells would be the choice.

## When nothing is suggested

A value below the cut-off goes to a person. Should Patram's reading be shown as a suggestion? Only if it is more likely right than wrong, because a wrong suggestion misleads the person who checks. So the rule is: below a chance of 0.5 nothing is offered. The chance comes from a model that learned on fit pages. On the 303 calibrate pages it is close to the truth where it matters: of 112 values below 0.5, 44 are right, and of the 556 above the cut-off, 98% are. The numbers are in results/abstain_rule.json.

## A first trade-off, measured

How much rounding should the sum check forgive on Indonesian receipts, where totals are often rounded to 100? The guess was 100. On 900 receipts:

| Forgive up to | Complains about a right amount | Notices a misread digit |
|---|---|---|
| 0 | 6.0% | 91.4% |
| 1 | 4.3% | 90.1% |
| 10 | 3.7% | 69.1% |
| 100 | 3.3% | 50.7% |
| 1,000 | 2.8% | 32.6% |

Forgiving 100 instead of 1 saves one false alarm in a hundred and loses 39 catches in a hundred. The guess was wrong. The setting is now 1.

## How Patram should be asked, measured

Everything here was chosen on fit pages. The first tables come from 31 of them with 158 labelled values, and their numbers are in results/wording.json.

| First reading | Right | Read, but wrong | Left out, but there |
|---|---|---|---|
| List of fields, first descriptions | 136 | 11 | 11 |
| List, better descriptions of the two dates | 135 | 16 | 7 |
| The same, day of the trip asked first | 137 | 13 | 8 |
| A form to fill in | 139 | 13 | 6 |

These pages cannot tell the four apart. What does differ is how many mistakes the second reading brings to light:

| First reading, second reading | Wrong values the second reading disagrees with | Right values it disagrees with |
|---|---|---|
| Form, then form | 1 of 13 | 3 of 115 |
| List, then form | 6 of 13 | 5 of 112 |

Asked twice in the same style, Patram repeats its mistakes. So the first reading is a list and the third is a form.

**What Patram says about its own certainty is worth nothing here.** Asked for high, medium or low, it said "high" for all 118 values it graded, and 14 of them were wrong. Asked for a number from 0 to 100, it said 100 for all 40 values it graded, and 3 of them were wrong.

**Its marks for unclear print hardly ever come.** Not one on 11 clean pages and on 6 blurred ones. On 6 pages blurred so much that 11 of 31 values were lost, it marked one.

**The yes or no question works.** A right value beats the same value with one wrong character 92.8 times in 100, and 94.5 times when the answer about a lookalike is added. The 95% range of that gain is 0.5 to 3.1. On Patram's own readings, 115 right and 12 wrong, the gain is 3.4 with a range from -1.6 to 8.4, so it is not proven there. The base run shows it: on the 500 test receipts, at a budget of 1%, the plain yes or no question accepts 17.8% of the printed values and the comparison with a lookalike 41.3%.

**One printed date counts for both.** Many tickets print a single date. Patram gives it as the date of issue and leaves the day of the trip empty, or puts a time such as 9:01 PM there. Four descriptions of the day, tried on 30 pages, gave 21, 19, 21 and 21 of 27 days right, so the words do not matter. The program now takes the one date for both when the day of the trip is empty, a time, or a piece of that same date. On 73 pages, 67 from fit and 6 from calibrate, the days of the trip went from 42 to 58 right of 58, and no right one was lost. The trust model is told when a date was taken over. The numbers are in results/dates.json.

**A bill that is already paid.** A paid hotel bill ends with a balance of 0.00, and Patram gives that balance when it is asked for the "final amount to pay". Asked for the final amount of the whole bill, it gives 0.00 on 2 instead of 9 of 40 fit pages, and 31 totals are right instead of 28. The 95% range of that gain is -1 to 8, so these pages do not prove it. The numbers are in results/totals.json.

**A total that is rounded on the paper.** At least 33 of 292 Indian totals in the calibrate set are rounded, and only 1 of 328 in the fit set. A sum check cannot tell the amount before rounding from the amount after it, so Patram itself has to pick the right one. On 34 rounded receipts, 33 from the training set and 1 from fit, it is right on 29. Two more labels are written oddly. The other three differ a little from their labels, and none of them is the amount before rounding. Naming the rounding in the question changed no answer, so the question stays as it is. The numbers are in results/rounding.json.
