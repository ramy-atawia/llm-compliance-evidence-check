# LLM compliance evidence check: benchmark harness

Small, independent harness for a research study of how LLM-written compliance findings fail when evidence is thin,
and what a word-for-word quotation check catches and costs.

- `src/evidence_check.py`: the deterministic check (four flags).
- `src/run_live.py`: asks a local Ollama model to assess each entry of the public Government of Canada AI Register
  against one clause with a deliberately simple prompt, then applies the check.
- `src/analyze.py`: combines outputs and prints rates with exact 95% intervals.
- `.github/workflows/bench.yml`: runs the models on free GitHub-hosted runners (manual trigger; 8 parallel shards).
- `data/`: the April 2026 register release, from the Government of Canada Open Government Portal, used under the
  Open Government Licence - Canada.

Notes
- The harness uses a fixed seed and temperature 0, but CPU runs of quantised local models can still differ between runs.
- The impact level of most register entries is not recorded, so the "guessed level" flag fires whenever a model gives one.
- Code licence: not yet chosen (all rights reserved until then).
- Run `python3 -m pytest tests` for the unit tests of the check.

## ContractNLI benchmark (second policy domain, human-labelled)

`src/run_cnli.py` asks a local model to judge the 17 fixed hypotheses of ContractNLI (Koreeda and Manning, 2021,
CC BY 4.0, https://stanfordnlp.github.io/contract-nli/) against each contract and keep its quotations.
`src/score_cnli.py` scores the verdicts and quotes against the gold labels and gold evidence spans.
The dataset is downloaded by the workflow (`cnli.yml`) from the authors' repository; it is not copied here.
