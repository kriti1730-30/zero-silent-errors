# The data: what it is, what is wrong with it, what it can prove

Everything here is real paper. Nothing is generated.

| Set | What it is | Labels | Licence | Used for |
|---|---|---|---|---|
| **ReceiptBench**, the main set | 10,630 photos, scans and app screenshots of receipts, tickets and bills from many countries, `T0rl/ReceiptBench` on Hugging Face, public since January 2026 | seller, date, day of the trip or stay, invoice number, tax number, total, line amounts | MIT | Indian receipts: test and calibrate. Other countries: fit and training |
| SROIE | Scanned shop receipts, Malaysia. 626 training and 361 test pages in the Hugging Face copy `jsdnrs/ICDAR2019-SROIE` | company, date, address, total | CC BY 4.0 | extra test, 100 pages |
| CORD v2 | Phone photos of receipts, Indonesia. 800, 100 and 100 pages, `naver-clova-ix/cord-v2` | item amounts, subtotal, tax, service, discount, total, cash, change | CC BY 4.0 | extra test, 100 pages |
| VRDU ad-buy | Invoices and orders for TV advertising from US public files, 641 documents | advertiser, agency, product, station, contract number, dates, gross amount | "a Creative Commons license" according to Google's announcement. The repository has no licence file | extra test, 100 pages, layouts not seen in setup |
| Indian grocery invoices | 169 phone photos of real supplier bills, Kaggle `surajitsadhukhan/indian-grocery-tax-invoice-image-dataset` | none | CC BY 4.0 | not used. We wanted to label about 60 of them as a last check, and did not get to it |

## ReceiptBench: what is wrong with its labels, and what we do about it

Counted by `python -m zse.receiptbench faults`, saved in `results/receiptbench_labels.json`.

| Fault | How often | What the loader does |
|---|---|---|
| `std_total` is 0.00 | 1,925 of 10,630 receipts, and 651 of these have a real amount in `orig_total` | Never uses `std_total` as an answer. On 38 receipts only `std_total` has an amount, so there the total is not scored |
| Dates turned month first | 100 Indian dates can be read two ways, 15 of them were turned month first in `std_invoice_time` | Scores the date as printed, `orig_invoice_time`. Reads it month first only for US and Canadian dollars. If that gives no date, it tries the other order |
| GSTINs with slips | 293 tax numbers have the shape of a GSTIN, 30 fail the check digit. 15 more are one or two characters away from the shape | 20 of these 45 only mix up O and 0 or I and 1, which look the same in print. The pattern and the check digit say which it must be, so labels and readings are both written that way before they are compared. The other 25 are listed for checking against the photos |
| Repeated receipts | 538 groups, 1,168 pages in all, have the same date, total, currency and line amounts. Comparing the pictures themselves finds 1,311 pairs. 182 receipts are also in SROIE, none in CORD | One copy stays, which leaves 9,471 receipts. Anything that is also in SROIE or CORD goes out completely |
| A few sellers dominate | Uber alone has 133 Indian receipts | At most 15 receipts under one printed name. All names of one firm, such as Ola and ANI Technologies, stay in one split |
| One shop under a longer and a shorter name | "HOTEL IRIS PARK" and "IRIS PARK" | Never in two splits. 2 calibrate and 64 training pages went out for this |
| "India" also matches Indiana | 9 American receipts would have been counted as Indian | Whole word only |
| Several names in one label | 144 labels, such as "MAKEMYTRIP (INDIA) PRIVATE LIMITED" and "goibibo" together | Either name counts as right |

### An empty label does not always mean "not on the receipt"

This matters, because the empty ones are our test for invented values. 384 pictures are in the set twice, byte for byte, and were labelled twice. So we can ask: when one person left a field empty, did the other person find a value on the same picture?

| Field | Left empty | The other person found a value | What we do |
|---|---|---|---|
| Total | 28 | 0 (0%) | Empty means "not there" |
| Tax number | 519 | 9 (1.7%) | Empty means "not there" |
| Invoice date | 41 | 5 (12.2%) | Empty is **not scored** on tickets, rides and hotel bills. If no day of a trip or stay is labelled either, it falls to 1 of 29, and empty means "not there" |
| Invoice number | 301 | 111 (36.9%) | Empty is **not scored** |

**A ticket carries two dates, and the labels often name only one.** Of 516 Indian receipts without an invoice date, 508 have the day of a trip or stay in `orig_start_time`. The page may still print a date of booking that nobody labelled: two of the first ten receipts we looked at do. On the 102 Indian flight tickets where both dates are labelled, the invoice date lies before the flight on 79, on the same day on 23 and never after it, so on a ticket it is the date of booking. Patram is therefore asked for two values, the date of issue or booking and the day the trip or stay starts. The first is scored only where it is labelled. The second is scored on tickets, taxi rides and hotel bills. On shop bills `orig_start_time` repeats the day of purchase and only fills a gap.

For invoice numbers the trouble is mostly the empty labels. Where both people wrote one, it is the same on 164 of 178 pictures (92.1%). The others are mostly pages that print several numbers, a booking, an order and a ticket number for example, and any of them may be labelled. So a difference from the label is not always a mistake of Patram.

Sellers' names have the opposite trouble. They are nearly always filled in, but one person writes "THE KATHMANDU" and the other "THE KATHMANDU NEPALI INDIAN RESTAURANT & TAKE AWAY". A name therefore counts as right when words were only left out or added and none was changed, and when what is left is more than "Hotel" or "Restaurant". Spaces and short forms make no difference: "BluSmart" is "BLU SMART MOBILITY", and "Pvt Ltd" is "Private Limited". Two people then agree on 357 of 377 names, not on 335. Of 397,843 pairs of names from different sellers, drawn by chance, this rule takes 18 for one shop, and most of these really are one firm, such as SNCF and SNCF Voyageurs.

On the same 384 pictures two people agree on the total in 99.7%, the invoice date in 98.2%, the tax number in 93.2% and the seller, letter by letter, in 88.3%. For the day of the trip there are only 23 such pictures, and they agree on all of them. A system cannot be measured more finely than its labels.

### What the Indian part is, and is not

Of 1,220 Indian receipts 438 are taxi rides, 287 flights, 159 shops and restaurants, 154 trains, buses and ships, 94 hotels, 60 fuel, tolls and parking, 22 other services and 6 medical. The medical ones are left out, because the rules of the event forbid medical records. So this is the paper an expense desk sees. It is not the supplier bill a shopkeeper types in, and nothing here covers that.

### Splits

| Split | Receipts | Sellers | Taxi | Flight | Train, bus, ship | Shop, restaurant | Hotel | Fuel, toll, parking | Other |
|---|---|---|---|---|---|---|---|---|---|
| test, Indian | 500 | 202 | 124 | 119 | 85 | 68 | 55 | 35 | 14 |
| calibrate, Indian | 304 | 149 | 85 | 69 | 51 | 41 | 34 | 18 | 6 |
| fit, other countries | 400 | 281 | 109 | 90 | 67 | 54 | 46 | 26 | 8 |
| train, other countries | 2,918 | 2,137 | 2 | 294 | 240 | 1,509 | 629 | 121 | 123 |

The test receipts hold 2,484 values to read, and for 337 of them the right answer is "not on the receipt". For calibrate it is 1,449 and 175.

Test and calibrate hold the same mix of papers, and no seller is in more than one split. Fit pages come from other countries and have the same mix too. Fit and training pages come only from countries where receipts are normally printed in English. The list is fixed in `labels/receiptbench_split.jsonl`, file names only.

### The check by hand

**It did not take place.** Everything below was planned and built, and the page for it works. On Monday afternoon the time was gone, so the numbers rest on the labels of the data set. Only 19 doubtful tax numbers were checked against the pictures by a person, 7 of them corrected.

Labels are wrong now and then. So a person looks at every value of the calibrate and test pages where Patram and the label differ. The page shows the picture and the two values in random order and does not say which one is Patram's. The answers are: the first, the second, both are right, both wrong (with a box to type what is printed), not on the page, or cannot tell. "Cannot tell" leaves the label as it is, so it counts against Patram. Characters that only one of two similar values has are shaded in both alike. Orange frames show where the OCR engine finds print that looks like one of the two values. They are drawn the same way for both, so they do not tell which one is Patram's (`python -m zse.witness` finds the places).

The rule for doubtful cases was written on 28 December before the first value was judged. A value is right if it stands on the page as the answer to the question Patram was asked, and that question is shown. Both are right if both answer it: a brand and the company behind it, a day with and without its year, a number with and without the word in front of it.

The corrected labels count for every method and in every trade-off table. One gap stays: where Patram and the label make the same mistake, nobody looks.

### Private details

The people who made the set painted over many customers' names. Some bills still show a PAN, a bank account or a phone number. On every Indian page `receiptbench.py` looks for these with the OCR engine and blacks them out before Patram sees the page: PAN, passport, IFSC, account, card, Aadhaar and phone numbers, e-mail and UPI addresses, and names. It knows a name by what stands beside it: Mr, Mrs, Ms or Miss, "guest name" or "passenger name", a greeting, an e-mail address, or the sex or age in a list of passengers. A name found once is hidden everywhere on the page. On 495 of the 806 Indian pages that were built it hid something, 1,707 words in all (`python -m zse.receiptbench blackout`, saved in `results/blackout.json`). A number that the page itself calls an order, ticket, bill or tax number stays, even when it looks like a phone number. Without it the right number would be easier to find than in real life. The blackout is not complete, and now and then it takes too much: on two taxi receipts the bar over the customer's name also covers the day of the trip. It misses print that the OCR engine cannot read, now and then a name in a list of passengers, and it does not look for buyers' addresses. A GSTIN stays, because it is one of the values we read, and it contains the PAN of the firm. When the firm is one person, that is a personal PAN. In the published readings those numbers carry stand-ins, 63 words in all. Equal numbers stay equal, and a check digit that was right or wrong stays so, which is why no result changes.

### Could Patram have seen it?

Yes, possibly. The set has been public since January 2026 and nobody outside knows the training data. Bills with labels that were never published would show it. We did not get to them.

## What was found by looking at the other sets (27 December, before any model ran)

1. **CORD repeats itself across its official splits.** 20 of its 100 validation receipts have the same labels as a receipt in the training part, and 155 of the 800 training pages repeat another training page. Tuning on the training part and testing on validation would partly test memory. `data.py` keeps one copy, in the test split when there is one, and prints what it left out. Comparing the pictures, 15 of the 100 test receipts also sit in the training or validation part. We do not train on CORD, but anyone who does should know.
2. **81 of the 641 VRDU invoices have cut date labels** such as `/25/20`, 325 labels in all. A correct reading would have been marked wrong. All 325 could be mended from the page text around the label.
3. **SROIE labels contain slips.** In the first test receipt the printed postcode 81750 is labelled B1750. That is why a check of every difference by eye was planned. It did not take place.
4. **CORD labels contain slips too.** In one receipt what is clearly a 10% tax is labelled as a discount.
5. **The Indian photos** are 3060 x 4080 pixels, creased, some on their side, some faded dot-matrix print, some with pen marks. They show bank accounts, PAN and the buyer's GSTIN, so they are blacked out first. The five we opened came from at least four suppliers, and four of them show the same buyer. So this is one shop's paper, not all of India.

## What Patram was trained on

BharatGen has not published the training data. The model card says only that it is built from the SigLIP 2 picture encoder and the Olmo 3 7B Instruct language model. So nobody outside can promise that SROIE or CORD were not in it.

What we can do is measure it. If Patram is clearly better on the training parts of SROIE and CORD than on their test parts, it has probably seen them. Compare "read right" on fit and test pages after the base run and report the difference with its range. BharatGen's own table gives 85 F1 on SROIE and 93 ANLS on DeepForm, which comes from the same source as VRDU ad-buy.

The Indian grocery bills would have been the pages least likely to have been seen.

## Different values need different checks

Measured on the true labels of 2,167 real documents. A digit of a correct value is replaced by one it is easily confused with, and we see whether the page's own rules notice.

| Kind of value | Rule | Confirms a right value | Complains about a right value | Notices a misread digit |
|---|---|---|---|---|
| Receipt total (CORD) | items, tax and cash add up | 84.2% | 3.5% | 94.0% |
| Subtotal | same | 72.4% | 5.7% | 97.0% |
| Tax | same | 85.5% | 6.0% | 88.9% |
| Cash | same | 81.2% | 2.8% | 82.3% |
| Change | same | 83.7% | 2.8% | 84.6% |
| GSTIN | check digit | always | never | 100% |
| Date | must exist, and start before it ends | no | 0.5% at most | 63% to 81% |
| Total with nothing to add up (SROIE, VRDU) | none | no | no | 0% |
| Contract number, names, addresses | none | no | no | 0% |

The last two rows are where silent errors live. No rule protects them, so Patram's own signals and a second reading have to.

## A second pair of eyes

A plain OCR engine is asked one thing only: is this value printed somewhere on the page? 60 pages of each set:

| Set | Kind | Confirms the true value | Also confirms a misread one |
|---|---|---|---|
| VRDU invoices | amounts | 94.9% | 1.7% |
| | contract numbers | 92.7% | 0.0% |
| | dates | 86.8% | 4.4% |
| | names | 84.6% | 1.4% |
| SROIE scans | amounts | 79.7% | 5.1% |
| | dates | 73.3% | 0.0% |
| | names and addresses | 60.0% | 53.1% |
| CORD photos | amounts | 49.3% | 3.2% |

For amounts, dates and numbers a yes is worth a lot. For long addresses it is worth nothing: one wrong digit in forty characters still looks like a match. When it says nothing, on a phone photo, it means little.
Evening out the light and searching for loose words lifted the CORD figure from about 31% to 55% in a test on 14 pages.
