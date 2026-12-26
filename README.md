# Russell Studies Machine Learning

This repository holds my machine learning study notebooks and project reflections: the math first, then neural networks, then what each project taught me. The projects themselves are on [my homepage](https://github.com/xqzr2000).

## Study notes

Most notebooks are dated by entry, so they also show the order I learned things in.

| Notebook | What it covers | Status |
| --- | --- | --- |
| [Math for data science](Math4DS_Notes_Done.ipynb) | Linear algebra, probability and statistics, tested in Python. From January 2026 | Done |
| [Math for machine learning](Math4ML_Notes_Done.ipynb) | Linear algebra again, with SymPy: Gaussian elimination, eigenvectors, Gram-Schmidt. From February 2026 | Done |
| [Token Monster](Token_Monster_Notes_first_half.ipynb) | From a first backpropagation demo to CNNs, attention and a first Transformer block. From March 2026 | First half |
| [APM notes](APM_Notes_on_Pause.ipynb) | Data mining and classical models: CRISP-DM, preprocessing, SMOTE, kNN and more. From May 2026 | On pause |
| [Understanding Mario](understanding_Mario_first_half.ipynb) | A Double DQN taken apart and rebuilt one class at a time, with the game running on my own PC | First half |

## Project reflections

- [Mario_Ops: So Many First Times](Project_Reflections/Mario_Ops.md): my first reinforcement learning project, from a study group notebook to AWS, agent harnesses and the decision to call it complete.
- [All reflections](Project_Reflections/README.md)

## Where the projects stand

*Updated December 26, 2026.*

| Project | What I'm learning from it | Status |
| --- | --- | --- |
| [Mario_Ops](https://github.com/xqzr2000/Mario_Ops) | Reinforcement learning, and testing whether the harness or the model deserves the credit | Complete |
| [Stanford CS336 Llama Adaptation](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) | Training language models from random weights, up to 1.38B parameters | Complete, all three tracks |
| [Qwen4-35B-A3B on Colab A100](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100) | Mixture of experts, hybrid attention and inference memory | Complete, v1.0.0 |
| CMU 11-768 assignments [1](https://github.com/xqzr2000/cmu-11-768-assignment-1), [2](https://github.com/xqzr2000/cmu-11-768-assignment-2) and [3](https://github.com/xqzr2000/cmu-11-768-assignment-3) | Building an agent sandbox, evaluating agents, and training one with reinforcement learning | Experiments complete |
| [Russell's BaseAgent](https://github.com/xqzr2000/Russells_BaseAgent) | Making a data-analysis agent reliable | DABStep and Spider 2.0-Lite closed. Next: a Kaggle Playground competition |
| [YouTube-SideKick](https://github.com/xqzr2000/YouTube-SideKick) | Recommendation, labelling and product analytics | Recommender done. SQL analysis in progress |
| [Russell's Scout](https://github.com/xqzr2000/russells-scout) | Running a data pipeline unattended | Running on timers, phase 4 of 6 |
| [Lab data pipeline](https://github.com/xqzr2000/lab-data-pipeline) | Lab data in PostgreSQL: validation, quality control and reporting | First version in progress |
| [SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR) | How a language model learns to see | Baselines and data checks done, not trained yet |

Together they cover how a language model is **made** (pretraining), **driven** (the harness around it), **judged** (evaluation) and **improved** (post-training).

**What I want to learn next:** retrieval, so an agent can find information before it reasons over it; and production, meaning a service that is deployed, monitored and A/B tested.

## "No, seriously, did you write the code?"

I start and drive these projects with a team of agents: ChatGPT, Codex, Claude, Antigravity and the Gemini-powered Colab agent. I go back and forth with them a lot and do plenty of editing myself. But the agents write most of the code and the explanations.

Writing the core functions by hand would turn a six-week tour of the LLM and agent stack into six months on two or three functions. My TypeScript experience taught the same lesson: when I write everything myself in an unfamiliar area, one blocker stops the whole project. So coding doesn't hold a project up, and my time goes into understanding the work and being able to explain it.

> The issue isn't who types the code. **It's whether anything proves I understood it.**

That proof is in the walkthrough notebooks, the reflections here, and [`showcase/`](https://github.com/xqzr2000/Russells_BaseAgent/tree/main/showcase) in BaseAgent: for each task, what broke, what I decided to change and why, and how I measured whether it helped.

### Where I still work by hand

- **Python, SQL and statistics.** This is my home domain, so I practise it separately. The math notebooks above hold code I wrote, had reviewed, corrected and explained in my own words. SideKick's [SQL practice notebook](https://github.com/xqzr2000/YouTube-SideKick/blob/main/notebooks/practice/SideKick_SQL_01.ipynb) is next.
- **Debugging when an agent goes in circles.** I caught the dead-server retry loop in CMU assignment 1 and the stalls in assignment 3. Reading code and diagnosing failures is part of the whole project.

**The split:** agents write the LLM and agent code, I own the decisions and the checks, and I keep my fundamentals sharp by hand.
