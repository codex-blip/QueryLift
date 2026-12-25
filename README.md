# QueryLift

Ask a database a question in English and get the SQL and its result. QueryLift measures how much three popular ideas improve one small open model (`Qwen2.5-Coder-1.5B-Instruct`): retrieval (RAG), asking again, and fine-tuning. Everything, including the training, ran on one laptop with 6 GB of video memory.

**[Explore all 1,034 test answers in your browser](https://codex-blip.github.io/QueryLift/)**: the website shows what the system answered, right or wrong, and runs the SQL on the real databases (one of the 20 is too large, so its results are saved). To ask your own questions, run the demo below on your own GPU.

![The demo answers a question about concerts](docs/demo.png)

## Results

Share of questions whose query returns the same result as the correct one, on the 1,034 questions of the [Spider](https://yale-lily.github.io/spider) dev set. The databases were not used for training or tuning. The plan was fixed before the test set was opened, and every variant ran once. What the rule brings alone, and asking again alone, was computed later from the saved answers.

| | Original model | Fine-tuned |
|---|---|---|
| One answer | 65.6% | 75.3% |
| One answer, similar solved questions in the prompt (RAG) | 64.5% | 71.6% |
| One answer, only the 5 most relevant tables in the prompt (RAG) | 65.8% | 74.7% |
| One answer, wrong table aliases repaired by a rule | 68.4% | 76.1% |
| Repair, then up to 3 more tries after an error | 70.1% | 76.8% |
| Repair, ask again until something is found | 73.8% | **79.2%** |
| Repair, vote over 9 answers | 74.9% | 79.3% |

**The chosen system gains 13.6 points, 95% interval [8.9, 17.9].** Queries that do not run fall from 16.7% to 1.7%.

- **Fine-tuning helps:** +9.8 points [5.6, 13.8] at no extra time per question.
- **Repairing and asking again help about as much:** +8.2 points [4.8, 10.8] without any training. The rule alone brings 2.8, asking again alone 7.5 [4.2, 10.3]. They repair many of the same failures, so the two do not add up. With the fine-tuned model, 1.8 answers on average are as accurate as a vote over 9.
- **RAG did not help when the model answers only once.** Showing only the 5 best tables changed +0.2 points for the original and −0.7 for the fine-tuned model, similar solved questions −1.1 and −3.8. On the validation set the original model copied table names and structures from the examples. The fine-tuned model was not trained with examples in its prompts. As other prompts for a second try, they are still part of the system.
- **What still goes wrong:** many different things. The more tables a question needs, the more often the answer is wrong: 12% with one table, 28% with two, 50% with three. The most frequent single cause is a table that was left out, 29 of the 215 failures, 16 of them in one database. These queries run, and most return rows that look normal. An AI model read all 215 failures one by one. In 28 of them the returned result is right and the reference query is wrong.

If nobody says which database is meant, the search finds the right one among 160 for 84% of the questions. The fine-tuned model then answers 63% correctly with one answer, instead of 75%.

Time per question on the laptop, measured on 50 validation questions one at a time: median 0.9 s, mean 2.2 s for the chosen system. The search for tables is not included and takes about a hundredth of a second.

## How it works

```mermaid
flowchart TD
    Q[Question in English] --> F[Find the database<br/>keyword and meaning search]
    F --> P[Prompt: question and tables]
    P --> M[Qwen2.5-Coder-1.5B<br/>with fine-tuned LoRA weights]
    M --> A[Correct wrong table aliases by rule]
    A --> X[Run the SQL<br/>read-only, 5 second limit]
    X -->|finds something| R[Result, SQL and the context used]
    X -->|error or nothing found| N[Next prompt: fewer tables,<br/>solved examples, random answers]
    N --> M
```

If none of 9 answers finds anything, it returns the first query that at least runs. In voting mode it collects several answers, and the most frequent result wins, an empty one only if no answer finds anything.

| Folder | Content |
|---|---|
| `src/querylift/` | the parts: executor, evaluator, prompts, search, model, voting, statistics |
| `scripts/` | one program per experiment; training and the long runs continue after a stop |
| `app/` | the demo: FastAPI and one page without a build step |
| `docs/` | the website with the saved answers, built by `scripts/build_site.py` |
| `runs/` | every saved answer and score |
| `analysis/` | small studies, and the causes of the failures that were read |
| `tests/` | about 2,300 tests, contract in `tests/SPEC.md` |

## Run it

You need Windows or Linux, an NVIDIA GPU with 6 GB and [uv](https://docs.astral.sh/uv/). It was only tested on Windows 11 with an RTX 4050. On Linux, write `.venv/bin/python` instead of `.venv/Scripts/python.exe`.

```
git clone https://github.com/codex-blip/QueryLift
cd QueryLift
uv sync --python 3.12 --group gpu --group demo
.venv/Scripts/python.exe scripts/download_spider.py     # all of Spider, 206 MB; unpacks the training part
.venv/Scripts/python.exe scripts/open_dev.py            # the dev databases
.venv/Scripts/python.exe scripts/download_model.py      # the original model and the search model, 3.5 GB
```

Then download the fine-tuned weights, `querylift-weights.zip` from the [latest release](https://github.com/codex-blip/QueryLift/releases/latest), and unpack the file in the project folder, so that `adapters/r16_all/step_11936/` exists. Start the demo:

```
.venv/Scripts/python.exe app/server.py                  # http://127.0.0.1:8000
```

To train the weights yourself instead of downloading them (about 3.7 hours):

```
.venv/Scripts/python.exe scripts/train_lora.py --name r16_all --rank 16 --visits 11942
```

Print the tables of the final test from the saved answers. To answer everything again (about 1.5 hours), move the folders `runs/dev_*` away and run `scripts/final_test.py` first.

```
.venv/Scripts/python.exe analysis/step6/table.py
```

Tests: `.venv/Scripts/python.exe -m pytest -q -n 6`. The website and the demo in a real browser (Edge, Chrome or Chromium):

```
uv run --no-sync --with playwright python -m pytest tests/test_browser.py -q -n 6
```

## Limits

- Spider databases are small and clean. Expect lower accuracy on a real company database.
- A query that runs can still be wrong. In voting mode the page shows how many answers agree. When all of them did, 89% were right in the final test, where the right database was given; when fewer than 80% did, 51%. If the system has to find the database, it picks a wrong one for 16% of the questions.
- The intervals are wide, because the test has only 20 databases. There was one training run.
- We count stricter than the official Spider script, which ignores a missing or needless `DISTINCT`. By its rules the same answers score 66.3% and 80.6%.
- Some right answers are luck: the query has a mistake that the small database hides. Altered copies of the databases show at least 23 such answers of the chosen system and 47 of the original model. Without them the scores are 77.0% and 61.0%, so the gain does not come from luck. A second check looked for answers that repeat a mistake of the reference query: with both corrections it is 76.9% and 61.4%.
- The original model may have seen Spider before. We cannot check that.
- Five of the 20 test databases resemble a training database. The gain is +18.4 there and +11.0 [4.9, 17.4] on the others.
- The demo is for one user on one computer. It has no login and should not be put on the internet as it is. Its 5 second limit cannot interrupt a single very long SQLite function call.

## More

- [REPORT.md](REPORT.md): every decision, rejected option, result and mistake
- [docs/demo_vote.png](docs/demo_vote.png): the demo in voting mode

## Licences

The code is under the [MIT licence](LICENSE). These parts have their own:

- Questions, queries and databases from Spider (Yu et al., 2018), in `data/`, `runs/`, `analysis/` and `docs/`: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), see [data/README.md](data/README.md)
- `third_party/`, the official Spider evaluation code: [Apache 2.0](third_party/test_suite_sql_eval/LICENSE)
- `docs/vendor/`, SQLite for the browser: [MIT](docs/vendor/LICENSE-sql.js)
- The original Qwen model: Apache 2.0
