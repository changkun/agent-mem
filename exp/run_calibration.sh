#!/bin/bash
# Probe grid with a binding character budget. Finished calls are cached, so rerunning resumes.
cd "$(dirname "$0")"; mkdir -p logs
( python3 run_probe.py --model claude-haiku-5-5 --seeds 0-4 --concurrency 6 --max-usd 2.5 --suffix _a > logs/c_haiku55a.log 2>&1 ) &
( python3 run_probe.py --model claude-haiku-5-5 --seeds 5-9 --concurrency 6 --max-usd 2.5 --suffix _b > logs/c_haiku55b.log 2>&1 ) &
( python3 run_probe.py --model claude-sonnet-5-6 --seeds 0-2 --arms FULL,SUM,IDX,GREP,BIDX,REBUILD --concurrency 7 --max-usd 9 > logs/c_sonnet56.log 2>&1 ) &
( python3 run_probe.py --model claude-opus-5-6 --seeds 0-1 --arms FULL,SUM,IDX,GREP,REBUILD --n-tool 6 --concurrency 6 --max-usd 9 > logs/c_opus56.log 2>&1 ) &
( python3 run_extra.py idle --model claude-haiku-5-5 --seeds 0-5 --concurrency 4 --max-usd 1 > logs/x_idle_haiku55.log 2>&1; python3 run_extra.py cadence --model claude-haiku-5-5 --seeds 0-5 --concurrency 4 --max-usd 1 > logs/x_cadence_haiku55.log 2>&1 ) &
wait
