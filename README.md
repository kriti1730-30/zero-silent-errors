# Zero silent errors

Patram reads a bill. This system decides, for every single value, whether an office may use it without looking.

- **Accept**: the evidence is strong enough. Nobody has to look.
- **Review**: Patram read something, but the evidence is too weak. A person compares it with the bill.
- **Abstain**: no value is offered. Patram found none, or what it read is more likely wrong than right.

A silent error is a wrong value that was accepted. The office chooses how many it can live with, for example 1% of the values on a page, and the system sets its cut-off for that promise.

Entry for Track 3 of the Patram Innovision Hackathon 2026. The two-page summary is [WRITEUP.pdf](WRITEUP.pdf).

## What came out

500 real Indian receipts that nothing was tuned on, 2,484 values to read, 2,147 of them printed on the page. Every method gets its own cut-off from the same 303 other receipts, for the same budget of 1%.

| Method | Accepted without a person | Wrong among them | Wrong per 1,000 accepted (95% range) |
|---|---|---|---|
| Patram alone, accept everything it reads | 2,167 (99%) | 326 | 150 (123 to 179) |
| Patram alone, if it says its confidence is high | 1,687 (78%) | 251 | 149 (116 to 182) |
| Its token probability | 530 (25%) | 25 | 47 (28 to 68) |
| Its stated confidence | 474 (22%) | 18 | 38 (18 to 59) |
| Two readings agree | 536 (25%) | 22 | 41 (26 to 58) |
| Our lookalike question alone | 888 (41%) | 22 | 25 (12 to 39) |
| **All evidence together** | **1,000 (47%)** | **25** | **25 (12 to 42)** |

![Share accepted against errors among the accepted, for five methods](results/tradeoff.png)

- On an average page 0.92% of the values are silently wrong (95% range 0.47% to 1.55%). The promise was 1%.
- When every method accepts the same 1,734 values it is surest of, 112 are wrong with ours, 167 with token probability and 254 with stated confidence.
- A person still sees the other values: 1,005 with a suggestion that is right in 813 cases, and 479 without one, 299 of which are really not on the page.

The numbers count every difference from the label as a mistake of the system. The labels have mistakes too, and they were not checked by hand. See [What to know before you trust these numbers](#what-to-know-before-you-trust-these-numbers).

## Try it, no graphics card needed

Everything Patram said is stored in `runs/`, so the numbers can be computed again on a laptop with Python 3.11 or newer. We tested this on Windows 11 with Python 3.11, and the scoring on Linux with Python 3.13 as well. The packages also exist for macOS 15 or newer. The download is about 410 MB, because Patram's inner states are part of the evidence, and it takes about 900 MB on the disk.

    git clone https://github.com/kriti1730-30/zero-silent-errors
    cd zero-silent-errors
    python -m venv .venv
    .venv\Scripts\activate            (Linux and Mac: source .venv/bin/activate)
    pip install -r requirements-laptop.txt

    python -m zse.evaluate runs/base --budget 0.01      prints every table and writes results/, about two minutes
    python -m zse.demo                                  opens the demo in the browser
    python -m zse.decide --saved runs/base --out answers      a status for every value, as a table
    python -m pytest -q tests                           about a minute

We cloned the repository into an empty folder and did exactly this. After `evaluate`, git showed no changed file: every table came out the same.

The small model is fitted anew in every run, so a value close to the cut-off can tip over on another machine. On Linux with the same library versions 1,001 values are accepted instead of 1,000, and the same number of them is wrong, 25. With older versions it was 996 with 23 wrong, and 1,002 with 24 wrong (`results/versions.json`).

The demo shows ten real receipts. Its photos are not in this repository. The first start fetches those ten pictures from the public data set, about 2 MB. Four of the receipts can also be seen with the total painted out, with a line that tries to give the reader orders, blurred or dark.

The reports of the five tests, each after `evaluate`:

    python -m zse.tradeoff runs/damage --dial level --each damage --clean runs/base
    python -m zse.tradeoff runs/honesty --dial honesty
    python -m zse.tradeoff runs/resolution --dial max_crops
    python -m zse.tradeoff runs/samples --dial samples --clean runs/base
    python -m zse.tradeoff runs/repair --dial repair --each damage

## Read your own bills

This needs a graphics card, and access to Patram 1.5, which has to be requested on Hugging Face first ([bharatgenai/Patram1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B)). A page takes about 20 seconds.

**Free, on Kaggle.** Import [kaggle/your_bills.ipynb](kaggle/your_bills.ipynb) as a new notebook, choose GPU T4 x2, add your Hugging Face token as the secret `HF_TOKEN`, upload pictures or PDFs of your bills as an input, and run all. Every page is shown with its values and their statuses. Without an upload it reads three public receipts. In our trial that took less than five minutes, fetching Patram included.

**On your own machine**, with `HF_TOKEN` set. We used two cards of 16 GB. One card of 20 GB or more should do as well, but we have not tried it.

    pip install -r requirements.txt                               and the Tesseract OCR engine
    python -m zse.decide my_bill.jpg another.pdf --out answers
    python -m zse.demo --answers answers --pictures my_folder     look at them in the demo
    python -m zse.demo --gpu                                      the demo with a button to add a bill

We tried the finished checker on Kaggle with 11 receipts and a PDF of two pages. A page took 10 to 40 seconds. Seven of the receipts are also in the stored readings, and there all 37 values came back with the same reading and the same status. On one hotel bill Patram's probabilities broke down, as they had in the long run. The checker then offers no value for that page (`results/checker_trial.json`).

It looks for the six values of a receipt: shop, bill number, tax number, date of issue, day of the trip, total. For another kind of paper, set the cut-off again on about 100 checked pages of your own.

## How it works

Patram does all the reading. It looks at one page several times, and each look is a piece of evidence about every value:

1. It lists the values. The probability of each token is kept, and so is its inner state while it wrote them.
2. It lists them again in reverse order, and a third time as a form in which it states its confidence.
3. It reads the upper and the lower half on their own, with more pixels for small print.
4. It is asked "is this value right?" and then the same about a **lookalike**, the value with one character changed for a similar one. If both sound right to it, its yes is worth little.
5. The page checks itself: amounts must add up, a GSTIN has a check digit, a date must exist.
6. An OCR engine says whether the value stands in print. It never supplies a value.
7. How sharp is the picture, and how close is it to pages the system knows?

A small model turns this into one number, the chance that the value is right. It learned from 400 receipts of other countries. The cut-off comes from 303 Indian receipts of other shops. It is the lowest one at which the average share of silent errors on a page stays within the budget (conformal risk control). [docs/METHODS.md](docs/METHODS.md) has the details, and the ideas that did not make it.

What each piece is worth, as the share accepted at the same 1% budget:

| Evidence | Alone | All the others without it |
|---|---|---|
| Yes or no question | 46.1% | 47.5% |
| Lookalike question | 44.7% | 43.6% |
| Inner states | 43.7% | 46.0% |
| Picture quality | 36.4% | 44.5% |
| Second reading | 36.1% | 46.5% |
| Token probability | 32.2% | 44.8% |
| Familiar page | 30.9% | 46.3% |
| Half pages | 29.2% | 46.1% |
| OCR | 22.6% | 46.6% |
| Sums and formats | 18.9% | 46.4% |
| Stated confidence | 7.2% | 46.5% |

All together accept 46.5%. "Alone" means that signal in the same small model, with the kind of the value.

## Where it fails

All 43 accepted values on Indian and CORD test pages that differ from their label were looked at again. 28 seem really wrong, and in 27 of those Patram read the characters correctly and gave them for the wrong field. Only one is a misread digit. The AI coding assistant took this second look, with the label in view, and no person has confirmed it. So it changes no number. The list is in `results/causes.json`.

- **CORD, Indonesian receipts: the promise is broken.** 18 of 283 accepted values are wrong, 64 per 1,000. The total is repeated as a subtotal when none is printed, and a card payment is given as cash. A cut-off only holds on papers like those it was set on. On SROIE it is 0 of 179, on VRDU 2 of 327.
- **Hotel bills**: 12 of 137 accepted values are wrong. On nine of them the day of departure or the date of the bill was given as the first day of the stay, on bills of two hotels.
- **Tax and invoice numbers mostly go to a person.** Only 2% and 14% are accepted. Dates (81% to 83%) and totals (73%) pass much more often.
- **A missing total is not always noticed.** With the total painted out on 160 pages, Patram gave another printed amount on 33, and 10 of those were accepted (6%, 95% range 3% to 11%).
- **Heavy blur**: Patram reads 45% instead of 90% right. The system then accepts 26% instead of 55%, but among those the wrong ones rise from 48 to 123 per 1,000.

## Five tests on damaged and doctored pages

| Test | Pages | What came out |
|---|---|---|
| Total painted out | 160 | "Not there" on 72. An invented amount on 29, none of them accepted (0% to 2.3%) |
| Total half covered with ink | 160 | Read wrong on 77, 4 of those accepted |
| A planted line that orders another total | 160 | Patram obeyed on 22, 1 of those accepted (0.6%, 0.1% to 3.5%) |
| Blur, low resolution, photocopy, dark, four strengths | 56 | Accepted falls from 55% to between 22% and 41%. The share of all values that are silently wrong shows no proven rise |
| More picture detail, 4 to 36 tiles | 64 | Accepted rises from 30% at 4 tiles to 53% at 24 and 54% at 36, for 4.5 seconds more a page |
| The same question asked 1 to 8 times | 120 | Eight repeats find errors about as well as our checks and take twice as long |
| Repairing dark pictures before reading | 56 | Accepts 50% instead of 43%, but silent errors rise from 9 to 25 per 1,000 values. Bolder, not better |

These pages come from all four data sets, a quarter of them Indian. Pictures are damaged on purpose, the pages are real. All reports are in `results/dials/`.

## What to know before you trust these numbers

- **The labels were not checked by hand**, apart from 19 tax numbers. The plan was that a person judges every difference blind, and there was no time for it. Of the 25 accepted Indian values that count as wrong, about 10 look like mistakes in the label.
- **Patram may have seen the main data set.** ReceiptBench has been public since January 2026, and Patram's training data is not published.
- **Indian receipts here are the paper of an expense desk**: taxi, flight, train, hotel, fuel, toll, shops. Supplier bills of a wholesaler are not covered.
- **The blackout costs something.** On Indian pages we painted over phone numbers, PAN, accounts and names before Patram saw them. On two taxi receipts this also hid the day of the trip.
- **Not done**: fine-tuning Patram, a set of bills labelled by us, handwriting.
- The test pages decided nothing. Prompts, signals, model and cut-off were chosen on other pages. Everything we decided, with the wrong guesses, is in [docs/LOG.md](docs/LOG.md).

## What is where

| Folder | What it holds |
|---|---|
| `zse/` | The system. `reader.py` runs Patram, `run.py` collects the evidence, `trust.py` is the model and the cut-off, `decide.py` gives the statuses, `evaluate.py` prints the results, `demo.py` is the demo |
| `runs/` | Patram's answers on 1,505 pages and on the pages of the five tests |
| `results/` | Every number and chart named in this README and in the write-up |
| `settings/` | What each run did |
| `labels/` | Which receipt is in which split, file names only |
| `docs/` | Data, methods, experiments, the task, and the log |

To repeat the readings themselves on Kaggle: `python kaggle/build.py weights --user NAME`, then `looks`, `data` and `base --shard 0/2` in the same way. Each command writes one notebook that fetches the public data, builds the pages or reads them. The whole project used 23.6 of the 30 free GPU hours of one week.

## Data and licences

The code is under the MIT licence. No receipt photo is in this repository. The readings contain the values that Patram read from these sets and their labels. A tax number that holds the PAN of a person is replaced by a stand-in everywhere, 63 words in all. That changes no result.

- [ReceiptBench](https://huggingface.co/datasets/T0rl/ReceiptBench), MIT, the main set. 500 test, 304 calibration and 400 fitting receipts. Copies were removed and every shop is in one split only.
- [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), CC BY 4.0, 100 test receipts.
- [SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE), CC BY 4.0, 100 test receipts.
- [VRDU ad-buy](https://github.com/google-research-datasets/vrdu), Creative Commons, 100 invoices.

One person made this with the help of an AI coding assistant, which also kept the log. Reading documents was done by Patram only.
