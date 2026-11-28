# Agentic AI Engineering · labs

Code-along notebook labs for the **Agentic AI Engineering** course. Each lab pairs with a concept lesson. You build the agent yourself, step by step, with real outputs from a real model.

| Lesson | Lab | Open |
|---|---|---|
| 2 · Tools: the model asks, your code acts | Build the shop's tool-using agent: four exercises, about 35–45 minutes | [Starter](https://colab.research.google.com/github/singhrobin123/agentic-ai-engineering-labs/blob/main/lessons/L02/lab/lab-starter.ipynb) · [Solution](https://colab.research.google.com/github/singhrobin123/agentic-ai-engineering-labs/blob/main/lessons/L02/lab/lab-solution.ipynb) |

## How the labs run
- **On free Colab, with no GPU and no API key.** The model is [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0), at a pinned revision.
- **Recorded and live.** Most model replies are replayed from our real run, so you get the same replies we did. Your Python still runs, so your changes can change the result. A recorded reply is only replayed for the exact conversation we recorded; anything else asks you to run the model live, and is never made up.
- **LIVE cells** generate new replies: in seconds on a GPU, or on a CPU (about 20–30 s each) when you set `RUN_LIVE_ON_CPU = True` in the setup cell.
- **Stuck?** Every exercise has `hint("N")` and `resync("N")`.
- **Colab's warning.** Colab says "This notebook was not authored by Google" for any notebook opened from GitHub. Read the code first if you like (it's all in this repo), then choose *Run anyway*.

## Run the checks locally
```bash
cd lessons/L02/lab
python run_notebook.py lab-solution.ipynb             # every cell, on the recordings
python run_notebook.py lab-starter.ipynb --until-todo # the starter stops at its first exercise
python test_checks.py                                 # each check catches the typical mistakes
```
`build.py` writes both notebooks from one source; edit it, not the `.ipynb` files.

## Licence
The code is MIT-licensed (see `LICENSE`). The course videos, narration and visuals are not covered by this licence; all rights reserved.
