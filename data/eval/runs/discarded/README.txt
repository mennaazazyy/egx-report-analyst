Discarded Dec 8, 2026: guarded run1 (from Q36) and run2 hit HTTP 429 because judge probes ran on the same API key
at the same time; the rails did not retry 429 and failed closed. Fixed (429 retry in rails + agent llm), both re-run.
