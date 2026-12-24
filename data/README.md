# Data

`splits/` contains questions and SQL queries from [Spider](https://yale-lily.github.io/spider) (Yu et al., 2018), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The Restaurants, GeoQuery, Scholar, Academic, IMDB and Yelp examples were prepared by Finegan-Dollak et al. (2018). Changes: new train and validation split, 3 examples with broken SQL removed, and difficulty and quality flags added. `dev.jsonl` is the Spider dev set with all its 1,034 questions, our final test; `final_plan.json` is the plan that was fixed before it was opened, and `manifest_dev.json` lists its related training databases. The saved answers in `runs/` and the notes in `analysis/` contain or describe parts of Spider and fall under the same licence. These files keep the same licence.

`raw/` is created by `scripts/download_spider.py` (training side) and `scripts/open_dev.py` (dev databases) and is not shared.

`retrieval/` contains rankings made by `scripts/retrieve_examples.py` and `scripts/retrieve_tables.py`: for every question the ids of the best train examples, and the best databases and tables. No questions or queries, only names and ids.
