"""Turn the asked-for jobs into a job list for Actions. Lines or words: SCROLL, SCROLL:OLD:NEW, blocks=N, seed=N, pairs."""

import json
import os
import re

text = os.environ.get("ASKED") or open("runs/request.txt").read()
blocks, seed, jobs, look = "60", "1", [], False
for line in text.splitlines():
    for word in line.split("#")[0].split():
        if word.startswith("blocks="):
            blocks = str(int(word[7:]))
        elif word.startswith("seed="):
            seed = str(int(word[5:]))
        elif word == "pairs":
            look = True
        elif re.fullmatch(r"\w+(:\d{14}:\d{14})?", word):
            jobs.append(word)
        else:
            raise SystemExit(f"not understood: {word}")
with open(os.environ["GITHUB_OUTPUT"], "a") as f:
    f.write(f"jobs={json.dumps(jobs)}\nblocks={blocks}\nseed={seed}\nlook={str(look).lower()}\n")
print(jobs, blocks, seed, look)
