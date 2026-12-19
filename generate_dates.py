"""Generate extra (synthetic) training data for the date-conversion task.

The lecturer's data (date_data.txt) only has years 500-2030 and only word formats such as
"27 august 1814" or "Nov 06, 1700". Models trained on it fail on later years
("27 august 4000") and on numeric formats ("12/25/2020", "2020-12-25").

This script writes generated/train.txt, generated/val.txt and generated/test.txt in the
same "YYYYMMDD # text" format. The training file holds 12,000 dates:
  * 6,000 dates in the lecturer's own word formats, with years 100-9999
    (so every digit 0-9 appears in every year position)
  * 3,000 dates as MM/DD/YYYY (US convention: month first), e.g. 12/25/2020 or 3/7/2020
  * 3,000 dates as YYYY-MM-DD (ISO), e.g. 2020-12-25
The validation and test files hold 1,200 dates each, in the same proportions.

Dates already present in date_data.txt are never generated, so the lecturer's test set
stays completely untouched.

Usage:  python generate_dates.py            -> generated/{train,val,test}.txt
"""
import argparse
import calendar
import os
import random

MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]
SHORT = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def random_date(rng, y_lo, y_hi):
    y = rng.randint(y_lo, y_hi)
    m = rng.randint(1, 12)
    d = rng.randint(1, calendar.monthrange(y, m)[1])
    return y, m, d


def word_format(rng, y, m, d):
    """One of the 48 surface formats of date_data.txt, chosen uniformly."""
    month = (MONTHS if rng.random() < 0.5 else SHORT)[m - 1]
    if rng.random() < 0.5:
        month = month.capitalize()
    day = f"{d:02d}" if (d >= 10 or rng.random() < 0.5) else str(d)
    year = str(y)  # 3-digit years are written without padding, as in the lecturer's data
    order = rng.choice(["dmy", "mdy", "mdy,"])
    if order == "dmy":
        return f"{day} {month} {year}"
    if order == "mdy":
        return f"{month} {day} {year}"
    return f"{month} {day}, {year}"


def slash_format(rng, y, m, d):
    """US MM/DD/YYYY; months and days are zero-padded half of the time."""
    if rng.random() < 0.5:
        return f"{m:02d}/{d:02d}/{y:04d}"
    return f"{m}/{d}/{y:04d}"


def iso_format(rng, y, m, d):
    return f"{y:04d}-{m:02d}-{d:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", default="date_data.txt")
    ap.add_argument("--out", default="generated")
    ap.add_argument("--n_word", type=int, default=6000)
    ap.add_argument("--n_slash", type=int, default=3000)
    ap.add_argument("--n_iso", type=int, default=3000)
    ap.add_argument("--eval_frac", type=float, default=0.1,
                    help="extra size of the validation set and of the test set, as a fraction")
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    with open(args.original, encoding="utf8") as f:
        original_dates = {line.split(" # ")[0].strip() for line in f if " # " in line}

    plan = [  # (formatter, how many for training, year range)
        (word_format, args.n_word, (100, 9999)),
        (slash_format, args.n_slash, (1000, 9999)),
        (iso_format, args.n_iso, (1000, 9999)),
    ]
    used = set(original_dates)
    splits = {"train": [], "val": [], "test": []}
    for fmt, n_train, (lo, hi) in plan:
        n_eval = round(n_train * args.eval_frac)
        rows = []
        while len(rows) < n_train + 2 * n_eval:
            y, m, d = random_date(rng, lo, hi)
            tgt = f"{y:04d}{m:02d}{d:02d}"
            if tgt in used:  # each date at most once; never a date from date_data.txt
                continue
            used.add(tgt)
            rows.append(f"{tgt} # {fmt(rng, y, m, d)}")
        splits["train"] += rows[:n_train]
        splits["val"] += rows[n_train:n_train + n_eval]
        splits["test"] += rows[n_train + n_eval:]
    os.makedirs(args.out, exist_ok=True)
    for name, rows in splits.items():
        rng.shuffle(rows)
        path = os.path.join(args.out, f"{name}.txt")
        with open(path, "w", encoding="utf8") as f:
            f.write("\n".join(rows) + "\n")
        print(f"wrote {len(rows):,} generated dates to {path}")


if __name__ == "__main__":
    main()
