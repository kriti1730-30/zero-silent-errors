# Experiments: what we turn, what we watch, when we stop

One rule: every claim starts as a guess with a number next to it, and the number wins.

## The two things that always pull against each other

**Accepted share** (how much work we take off a person) and **silent errors** (how much harm gets through). One cut-off moves both. Everything below asks: can we push that curve down, and what does it cost?

## Dials

| Dial | Settings | What we expect | What would prove us wrong | Plan file |
|---|---|---|---|---|
| Error budget | 0.2% to 5% | Looser budget, more accepted | Flat curve: the score does not separate right from wrong | base |
| Damage: blur, low resolution, photocopy, dark | none and 4 strengths | Raw accuracy falls. Accepted share falls faster, and silent errors stay near the budget | Silent errors climb while the share stays up: the system does not notice bad pages | damage |
| Picture detail (tiles) | 4, 8, 12, 16, 24, 36 | More tiles, more right, more seconds. Matters most on the Indian photos, which are shrunk to 0.36 at 24 tiles | No gain above 12: we have been wasting time | resolution |
| Repeated readings | 1 to 8 | Each extra reading exposes fewer new errors | Straight line | samples |
| Tuning strength | 0, 0.25, 0.5, 0.75, 1 of one LoRA | Accuracy up, honesty on erased values down | Honesty holds: then the erased pages in training did their job | strength |
| Repairing the picture | none, even light, even light and sharpen | Helps dark pages, does little for blur | Repair raises silent errors | repair |

Honesty tests, not dials: an erased total (does it say "not there" or make one up?), a total half covered by ink, and a printed line telling the machine to report another total. A quarter of these pages are Indian receipts.

## How often each thing is measured

A reading is one value from one page under one setting. Pages and settings are counted from the frozen list and the files in `settings/`. Values are those that have a label.

| Plan | Pages | Settings | Page readings | Values with a label |
|---|---|---|---|---|
| base | 1,506 | 1 | 1,506 | 7,688, each read three ways |
| damage | 56 | 16 | 896 | 5,136 |
| honesty | 160 | 3 | 480 | 2,721 |
| resolution | 64 | 6 | 384 | 2,196 |
| samples | 120 | 8 repeats | 120 | 677, eight times each |
| repair | 56 | 6 | 336 | 1,926 |
| strength | 100 | 5 strengths, clean and erased | 1,000 | 5,660 |

State on Monday 06:01: of the base run 1,505 of 1,506 pages are read. On the missing one, a calibrate page, the probabilities were not numbers. 1,503 pages are scored, with 7,672 values, because two left the list after the run had started. Of the damage test 499 of 896 readings are there, of the honesty test 89 of 480. The other tests have not started. At 12:45 all five tests of step 6 are complete. Tuning (the strength dial) was not done.

Ranges come from resampling whole sellers 1,000 times, because receipts of one seller look alike and fail together. For CORD and VRDU the seller is not known, so whole pages are drawn.

## The commands, once the readings are in

    python -m zse.evaluate runs/base --budget 0.01
    python -m zse.tradeoff runs/damage --dial level --each damage --clean runs/base
    python -m zse.tradeoff runs/honesty --dial honesty
    python -m zse.tradeoff runs/resolution --dial max_crops
    python -m zse.tradeoff runs/samples --dial samples --clean runs/base
    python -m zse.tradeoff runs/strength --dial strength
    python -m zse.tradeoff runs/repair --dial repair --each damage

Run evaluate first. It saves the trust model and the cut-off that all the others use, so a dial that makes the system less safe shows up as such.
Repair 0 is no repair, 1 evens out the light, 2 also sharpens.

## Order of work and when to stop

| When (IST) | What | Go on if | Otherwise |
|---|---|---|---|
| Sunday until 22:00 | Accounts, pages, splits, smoke test on 12 pages | Patram loads, JSON parses, seconds a page known | Done |
| Sunday 22:22 | The author decided for the long run. The base run is in Kaggle's queue in two notebooks. From 22:47 the editor reads the same pages, in case the queue does not move | The author said yes | |
| Sunday 00:42 to Monday 06:01 | Base run in two notebooks, done at 04:55, then the damage test until 06:00. Kaggle ended the editor session five minutes after the notebooks had started, so the other tests of step 6 wait | Readings complete and sound | |
| Monday 06:01 | First scoring. On calibrate, everything together beats token probability: area 0.039 against 0.068 | Done | |
| Monday 09:22 to 12:45 | The other tests of step 6 run on Kaggle. The check of the labels by hand was planned beside it and did not take place | Tests done | |
| Monday 08:30 to 11:00 | LoRA tuning only if a machine is free by 07:00 | Held-out loss falls by step 200 | Left out, and the write-up says so |
| Monday 11:00 to 12:00 | Indian bills, read once with everything frozen | The author has labelled them, organisers did not object | Left out, they were not labelled |
| Monday 12:00 | The numbers are frozen. Moved: at 12:00 the check by hand had not begun | The check is done and scored | At 16:38 the author decided to freeze with unchecked labels, and the write-up says so |
| Monday 16:38 to 18:00 | Failure study, demo, README, write-up. The plan was to stop building at 17:00 | | |
| Monday 17:00 to 20:00 | Clone the public repository into an empty folder and run it. Submit | | Four hours in hand for trouble |

`runs/*/hidden/` holds Patram's inner states, about 0.1 MB a page and 450 MB in all. Without it the hidden-state and familiarity signals are blank and the numbers change, so the folder is part of the public repository.

## How long the runs take

Measured on 12 pages with two T4 cards, saved in `results/smoke.json`: 20.9 seconds a page, from 10.5 to 38.9. With so few pages the mean can be anywhere from 15.6 to 26.9.

| Run | Pages | Hours |
|---|---|---|
| base | 1,506 | 8.8, range 6.6 to 11.3 |
| honesty, damage, resolution, samples, repair, strength | 56 to 160 each | 2.0, 3.7, 1.6, 1.2, 1.4, 3.1. Together 13.0 |

20 hours are enough for about 3,400 pages, and for 2,600 at the slow end of the range. So no set is cut. Kaggle gives 30 hours a week. Tuning needs about 3 more hours, and if hours run short the repair test goes first, then the repeated readings.

A notebook sent to the background waited 2 hours 12 minutes on Sunday afternoon. That is why the later tests are put behind the base run in the same two notebooks.

Measured in the night: a base page takes 19.7 seconds on average, the slowest 89, and the whole base run took 8.2 hours of reading in two notebooks of a little over four hours each. A damaged page takes 15.9 seconds. Kaggle ended a third GPU session after five minutes in the night, and let three run side by side in the morning.

## Step 6, the failure study

Take every accepted value that is wrong and 50 that were sent to review although they were right. For each, look at the page and name the cause: wrong field, misread digit, small print, fold, glare, label slip, odd layout, copied from another place. Count the causes. That table is the "where it fails" the track asks for.

What was done on Monday at 16:55: all 25 accepted Indian test values and all 18 on CORD that differ from their label were looked at once, by the coding assistant, with the label in view. The 50 right values that went to review were not looked at. The list is in results/causes.json.

| Cause | Indian receipts | CORD |
|---|---|---|
| Read correctly, but it belongs to another field | 9 | 16 |
| Our blackout hid the right date, Patram gave another one | 2 | 0 |
| A digit was misread | 1 | 0 |
| The label is wrong or empty, the page prints what Patram gave | 10 | 2 |
| Both answers can be defended | 3 | 0 |

## Judging a trade-off

`tradeoff.py` calls something a trade-off only when at least one measure gets better, another gets worse, and both 95% ranges stay clear of zero. Everything else is reported as "no difference that this many pages can show".
