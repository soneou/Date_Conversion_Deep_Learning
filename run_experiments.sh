#!/bin/sh
# Reproduces every result in the report.
set -e
python date_conversion.py --out results                          # main experiment (100% of train)
for f in 0.02 0.05 0.10 0.25; do                                   # data-efficiency study
  python date_conversion.py --train_frac $f --out results/frac_$f
done

# Extra experiment: lecturer's data + generated data
python generate_dates.py                                           # -> generated/{train,val,test}.txt
python evaluate_generated.py                                       # original model on generated test
python date_conversion.py --extra generated --out results_generated
for f in 0.25 0.50; do                                             # how much generated data is enough?
  python date_conversion.py --extra generated --extra_frac $f --out results_generated/extra_$f
done
python make_report_figures.py
