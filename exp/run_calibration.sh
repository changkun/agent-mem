#!/bin/bash
# Calibration grid. Finished calls are cached, so rerunning resumes.
cd "$(dirname "$0")"; mkdir -p logs
run() { python3 run_probe.py "$@" ; }
( run --model claude-haiku-5-5 --seeds 0-9 --concurrency 10 --max-usd 4 > logs/cal_haiku55.log 2>&1 ) &
( run --model claude-sonnet-5-6 --seeds 0-3 --concurrency 6 --max-usd 14 > logs/cal_sonnet56.log 2>&1 ) &
( run --model claude-opus-5-6 --seeds 0-2 --n-tool 6 --concurrency 6 --max-usd 18 > logs/cal_opus56.log 2>&1 ) &
( run --model claude-haiku-4-5 --seeds 0-3 --concurrency 5 --max-usd 8 > logs/cal_haiku45.log 2>&1 ) &
wait
