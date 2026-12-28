# What Track 3 asks for, line by line

Read from the HackerEarth event page on 27 December 2026. The wording here is ours. Check the page once more before submitting.

The question: how can Patram's answers be accurate enough to trust without a person checking each one?

## Must have

| Asked for | What we hand in | Where it is made |
|---|---|---|
| A public repository with a system that gives every answer a status: accept, send for review, or abstain | `zse/`, with a small demo. With a graphics card it takes any bill, without one it shows ten that were read before | `decide.py`, `trust.py`, `demo.py` |
| Evaluation on public benchmarks | SROIE and CORD test sets, VRDU ad-buy invoices with layouts never seen in setup | `settings/base.json`, `evaluate.py` |
| A stress test set of our own | The same real pages, damaged in measured steps, with erased values, covered values and planted instructions. The Indian bills we wanted to label by hand were not done | `damage.py`, `settings/damage.json`, `settings/honesty.json` |
| Accuracy on accepted answers against the share sent to a person | The trade-off curve and the budget table | `evaluate.py`, `results/tradeoff.png` |
| One script that runs the evaluation and prints the results | `python -m zse.evaluate runs/base` works on the saved readings in about two minutes. `zse.run` repeats the readings on a GPU | |
| Video, 3 minutes at most. Write-up, 2 pages at most, covering problem, approach, results, failures, next steps | `WRITEUP.pdf`, and the video with the entry | |

What wins, in their words turned into a target: most answers accepted, very few wrong among them, and the trade-off between the two shown clearly.

## Questions they raise, and our measured answer to each

| Their question | Our experiment |
|---|---|
| Which signals tell you an answer can be trusted? Own abstention, agreement, rule checks, token probabilities, re-reading a cropped region | "What each signal is worth" table: accepted share without each signal, and with each one alone |
| How much accuracy is lost on blurred, skewed, photocopied or handwritten pages, and can you win it back? | Dose curves for four kinds of damage at four strengths, and the repair test. Handwriting is not covered by these sources. Say so |
| Can hidden instructions on the page change the output, and can you stop it? | The trap test: how often Patram obeys, how often an obeyed value is accepted |

## How the 100 points are given, and what earns them here

| Points | For | Our plan |
|---|---|---|
| 25 | Evaluation quality: relevant public benchmarks, gaps filled with a well-built test set, fair baselines, honest failures | Four public sets, 500 Indian receipts for the headline. Repeated pages removed from the official splits. Eight simpler methods as baselines, each with its own best cut-off. For token probability the best of three ways to compute it, chosen on the fit pages. We wanted a person to judge every disagreement blind. That did not happen, and the write-up says so |
| 25 | Results: clear gains that hold when they re-run and test on their own pages | The leave-one-source-out table is the honest forecast for judges' own documents. Saved readings make the numbers repeatable |
| 20 | Use of Patram beyond plain reading: OCR 3.0 prompts, element parsing, abstention, clever ways round its limits | The lookalike question, confidence per value, half-page reads against the 24-tile limit, hidden states |
| 15 | A real user and process in India | The accounts desk of a small firm that types in travel and shop receipts. We have not talked to one |
| 15 | Demo, README, video, write-up | Done, the video is recorded by the author |

## Rules that can disqualify

- Patram must do the document reading. Other open models may help.
- Synthetic, public or clearly permitted documents only. Never real Aadhaar, PAN, bank or medical records.
- Respect every benchmark's licence. Never train on a benchmark's test data.
- Results that do not reproduce get no points for Results.
