Measured on the 50 schemas of `bench/speed.py` (`speed_before.json`, `speed.json`) and, for the state machine, 153
schemas of a separate profile. Same machine throughout: 4 cores of an Intel Xeon with AMX, no GPU.

| change | measured | before | after |
|---|---|---|---|
| plain-text tokens masked in one go, by length | mask p99 | 1487 us | 38 us |
| | compile and all masks, mean per token | 98 us | 44 us |
| only visit byte classes that have an edge | determinize, mean per schema | 1.9 ms | 1.6 ms |

The first version of the plain-text change did nothing: the state right after the opening quote is not the state
the string loops in, so the check for a loop never passed.
