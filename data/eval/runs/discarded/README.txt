Discarded Dec 8, 2026: guarded run1 (from Q36) and run2 hit HTTP 429 because judge probes ran on the same API key
at the same time; the rails did not retry 429 and failed closed. Fixed (429 retry in rails + agent llm), both re-run.
guarded_run1_quota2.jsonl: second attempt (35/min, then 20/min) - the key was still throttled (429s on most calls).
guarded_run1_dns.jsonl: the Mac lost its internet connection (DNS error) - every rail call failed, all refused.
The final guarded runs ran at 10 calls/min (data/eval/runs/guarded_run1.jsonl, guarded_run2.jsonl, scripts/eval_chain.sh).
