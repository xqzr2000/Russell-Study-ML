# Russell Studies Machine Learning

This repository collects my machine learning study notebooks, progress, and reflections. [View my project portfolio](https://github.com/xqzr2000)

## Study notes

- [Math for data science](Math4DS_Notes_Done.ipynb)
- [Math for machine learning](Math4ML_Notes_Done.ipynb)
- [APM notes](APM_Notes_on_Pause.ipynb)
- [Token Monster](Token_Monster_Notes_first_half.ipynb)
- [Understanding Mario](understanding_Mario_first_half.ipynb)

## Project reflections

- [Mario_Ops — So Many First Times](Project_Reflections/Mario_Ops.md) — my first reinforcement learning project, from Colab and AWS to agent-harness experiments and the decision to call it complete.
- [All reflections](Project_Reflections/README.md)

---

> Agent, please keep me on a plan!

## 0. On my deck (Dec-21-2026)

- Done (Dec 20): CS336 Track 3, restarted Dec 19 and finished in one 24-hour push. A 1.38B model trained from random weights on 8×H100s reached DCLM CORE 0.2584, level with GPT-2 XL's 0.2565. After SFT and DPO, both chat models are on [Hugging Face](https://huggingface.co/xqzr200/Llama-CS336-Track3-1.4B-SFT), for USD 156.10 on Modal. The CS336 repo is now complete with all three tracks: learn, practice, challenge.
- Done (Dec 20): first self-hosted Qwen4-35B-A3B on a Colab A100 (Ollama + Gradio). Track 3 already covered download-load-chat, so the [repo](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100) moved from "fit it on an L4" to learning sparse MoE and hybrid attention. The architecture studies are planned.
- Done (Dec 18): Mario_Ops called complete, with its [reflection](Project_Reflections/Mario_Ops.md).
- Done (Dec 13): DABStep closed after five versions, 51.1% → 79.3% (mean of two runs), with its walkthrough notebook and `showcase/` folder in BaseAgent. Left for me: "What I learned" (§13 of the walkthrough) in my own words.
- Done (Dec 6): finished the 124M model and SST-5, so the CS336 repo is complete; GPT-2 XL (its Track 3) was paused that day, then restarted Dec 19 (above).
- Now in BaseAgent: Spider 2.0-Lite (SQLite part) is under way: rounds v2–v4 and a read-only SQLite MCP round by Dec 19, with "What I learned" written alongside. After Spider: DABStep's new version (Jack-v5 unchanged first, then improvement rounds). Its release date isn't known, so a Kaggle Playground competition fills the wait.
- Modal track (2 h a week, separate from BaseAgent): the A3 notebook first, then SmolOCR. Each gets its own cloud-walker notebook, because renting Modal GPUs is experience I want employers to see. A2 (Dec 8) and A1 (Dec 12) notebooks are already reworked.
- [SideKick](https://github.com/xqzr2000/YouTube-SideKick): stage 1, the YouTube recommender, is done, and I stopped collecting my own data (Dec 21) because I use YouTube too rarely. Now, about 2 h a week until Jan 11: the [SQL practice notebook](https://github.com/xqzr2000/YouTube-SideKick/blob/main/notebooks/practice/SideKick_SQL_01.ipynb) and its report, written by me. After that: the [public benchmark](https://github.com/xqzr2000/YouTube-SideKick/blob/main/docs/benchmark-plan.md), MIND-small first, then KuaiRec.
- Scout: finish Phase 4 (the relevance rules switched over Dec 7, task 0004 merged Dec 11), then Phase 5, a **requirements report** on Scout's postings, results by Mar 15 (see [section 2](#2-turning-scouts-output-into-evidence)).
- Lab experience: fill in the private inventory of what I did, read my employment agreement, draft the resume bullets. No repo yet.

---

## 1. What I'm missing

My four projects cover how an LLM is **made** (pretraining), **driven** (harness), **judged** (evaluation) and **improved** (RL post-training). Measured against my target role (look at a business, design experiments, build agents that gather and analyze data, deliver insight), three gaps stand out:

1. **Data, oddly enough.** None of the four projects works on a database, a warehouse or a business question. For a "data scientist who builds agents," this is the largest gap. It's also where my lab experience (instrument data → SQL → LIMS) becomes a story only I can tell.
2. **Retrieval and memory.** None of them does RAG, embeddings or search. Most real agents need to find information before they reason over it.
3. **Production.** I've used Docker and Modal, but haven't deployed a service, monitored it, or run an A/B test on it. A/B testing especially is core data science, and interviewers will ask about it.

Lower priority: multi-agent frameworks. (Supervised fine-tuning for generation and DPO were on this list until CS336 Track 3 did both on Dec 20; MCP until Spider's SQLite MCP server on Dec 19.)

### Assignments and projects that fill them

**1. Flagship: a data-analysis agent on a public benchmark.** This fills gaps 1 and 2 and reuses what I have: the A1 harness, the A2 evaluation skills, and the cloud setup. The agent is the data scientist in [Russell's BaseAgent](https://github.com/xqzr2000/Russells_BaseAgent), coordinated by Jack. Two targets:
- **DABStep (done Dec 13: 51.1% → 79.3% over five versions, [showcase](https://github.com/xqzr2000/Russells_BaseAgent/tree/main/showcase/02-dabstep)):** a multistep data-analysis agent benchmark with 450 questions in easy and hard settings. It tests multi-step reasoning over mixed inputs: unstructured documents, lookup tables, and schema metadata. Iterate on the dev split locally, then submit to the leaderboard.
- **Spider 2.0-Lite (committed, moved earlier):** a text-to-SQL benchmark with 547 realistic examples across BigQuery, Snowflake, and SQLite databases. Only the SQLite part (135 examples over 30 databases), so no cloud warehouse accounts are needed, and the gold results of all 135 are published, so every example can be scored locally (checked Dec 12). Retrieval comes in naturally, because the agent has to find the right tables and columns. DABStep finished early (closed Dec 13), so Spider gets its own slot from Jan 18. If time runs short, this is still the first thing to shrink.

**2. Kaggle: one Playground Series competition** *(dropped Dec 8, back Dec 13: it fills the time between Spider and DABStep's new version, whose release date isn't known. Why it was dropped still needs an answer before it starts: starting from the Kaggle page needs a browser, and browsing costs too many tokens on a paid API)*. Kaggle is the reputation a data science major is expected to have, so it stays in the plan. One live tabular competition with a real leaderboard, done well: a fixed CV split, a baseline, one idea per experiment with its CV score, and a final submission. The same agent does it with me (it runs the stages, I review and submit by hand), so it also tests the harness on a classic DS task before the benchmarks. It comes after the card-classifier task in BaseAgent, a Kaggle image dataset that I used to build up the agent's harness.

**3. CMU 17-645, Machine Learning in Production.** This fills gap 3.
- It covers building, deploying, assuring, and maintaining software products with machine-learned models, from classic ML to LLMs to AI agents. Slides and assignments are on GitHub under a Creative Commons license.
- Relevant pieces: Lab 07 (Agents and MCP), I3 (MCP and Security), Lab 08 (Prometheus and Grafana) and M3 (Monitoring and CD).
- A/B testing isn't an assignment topic there, but a lecture covers it.

Plan: deploy the data agent from project 1, monitor it, and run my own A/B test of two harness versions on the same DABStep questions. The deployed agent is also Jack at his public URL.

**4. Optional: CS336 Assignment 5.** It rounds out post-training: supervised fine-tuning, expert iteration, GRPO and variants, RL on Qwen 2.5 Math 1.5B to improve MATH, plus an optional Part 2 on safety alignment such as DPO. It overlaps a lot with A3's GRPO and with Track 3's SFT and DPO, so only if there's time.

Considered and not used: Stanford CS329Z covers RAG, memory and multi-agent systems, but only the assignment descriptions are public; the starter code is not.

Parked (July–August buffer or later): a chemistry dataset challenge, more Kaggle competitions, and a 17-645 course-pack pilot (Jack learning the course as skills).

## 2. Turning Scout's output into evidence

[Scout](https://github.com/xqzr2000/russells-scout) collects data science and ML postings in Vancouver every day. One requirement keeps coming up: **five years of experience**. I don't have any under a Data Scientist or MLE title.

That isn't a reason to walk away from those jobs. It's a reason to plan.

### The rule

**I don't fabricate my resume.** I don't retitle old jobs or bend my past into the shape of a posting. Instead, I turn the requirements into work I can show and explain.

### The 5-year requirement, honestly

- **My lab years count as related experience.** I designed a lab's data operation: instrument data into SQL and the LIMS, automated analysis, and data-quality rules used every day. Many postings ask for experience "in data science, analytics *or a related field*." I describe that work accurately, in data vocabulary, without calling it data science.
- **Projects prove the modern part** (ML, LLMs, agents, production), but they don't replace years at a hard screen. Projects show skills, judgement and initiative; my lab years answer the years question.
- **Check the bar with data, not impressions.** I'm aiming at mid-level to senior roles, and 5+ years is often just the senior bar. Scout can tell me how many postings ask for less.

### The plan

1. **Scout Phase 5, a requirements report** ([plan](https://github.com/xqzr2000/russells-scout/blob/main/docs/phase5-plan.md)), results by Mar 15. From the postings that have a description: years required (≤2, 3–4, 5+, and whether "related field" counts); how often each skill and tool appears; and which postings value lab, scientific or manufacturing experience. Rules only, zero tokens, like the rest of Scout. Only counts and rates go public; the postings stay on the box.
2. **A coverage grid**: frequent requirement × project or lab experience that shows it. The roadmap changes only where a frequent requirement has no evidence at all. No new projects just to tick boxes.
3. **An evidence sheet**: each frequent requirement → my honest proof (a lab bullet, a `showcase/` folder, a notebook). It becomes my resume bullets and Jack's material.
4. **The lab story.** A repo that rebuilds my lab data system on synthetic data, plus one piece of ML I'd add today, designed around the company's confidentiality: nothing copied, no names, no real data. Planning first (private); the repo is a candidate for the Mar 29 flex slot, decided after the requirements report.
5. **Refresh quarterly**, not continuously.

### What Scout's data can and can't tell me (checked Dec 2)

- **321 jobs so far, 130 with a description (40%).** Only job-board enrichment gives descriptions; WorkBC has none. That should grow to about 250 by mid-March (an estimate).
- **Years and skills: enough data**, with rates good to about ±9 points. Splits by my labels are weaker (about ±14 points).
- **Domain (lab, scientific, manufacturing): the weak spot.** Employers' own career sites, where those employers most likely post, almost never come with a description, and the title search may miss domain roles entirely. So **a low domain count is a lower bound, not proof that there's no demand.**
- **How years are counted:** each job by its highest required minimum (ranges by their low end), with preferred years reported separately, plus flags for "related field / equivalent" and "degree substitute." I hand-check 30 jobs, and the rule has to match my reading on at least 27.

**Open, to settle before March:** the Mar 29 flex decision (how much of the slot goes to the lab repo) leans on the domain question, which Scout answers least well. Either (a) let it also rest on what Scout measures well, such as how many jobs accept "related field / equivalent" experience and how often SQL and data-quality work come up, or (b) treat the domain count as a lower bound and decide on judgement.

### Where it lives (decided Dec 2)

- **In Scout**, not in a new repo: the postings and my labels are already in its database, and they must stay on the box.
- **Not in BaseAgent, for now**: BaseAgent runs in Codespaces on the OpenAI API (the data would have to leave the box), and its queue is full until June.
- **Later, a BaseAgent test**: once the data scientist can query SQL, ask it the report's questions and grade it against the rule-based answers. Parked until after DABStep and Spider.
- **Scout's job stays narrow**: it finds jobs and reports on them. The building happens in the roadmap below.

---

## 3. Order to fall 2027

About 30 weeks × 3 hours ≈ 90 hours of BaseAgent sessions to June 30, plus 2 hours a week on a separate Modal track (updated Dec 13: DABStep closed after five versions, well ahead of plan, so Spider starts now instead of Jan 18). Two BaseAgent sessions a week go to the current task, one to my self-interview or to checking BaseAgent changes.

| Dates | Task | Weeks | Status |
| --- | --- | --- | --- |
| Nov 30 – Dec 5 | Close the card-classifier task: last harness fixes, one confirming run, its `showcase/` folder | 1 | done |
| Dec 8 – Dec 13 | DABStep: five versions and seven full runs, 51.1% → 79.3% (mean of two runs); a review of the agent's step-by-step logs, repeat runs to measure the noise, the walkthrough notebook and the `showcase/` folder. Started early when Kaggle Playground was dropped | 1 | done |
| Dec 14 – Mar 28 | Spider 2.0-Lite, SQLite part, with a SQLite MCP server (schema search and read-only queries). In December, alongside: the DABStep write-up only I can do, "What I learned" (§13 of the walkthrough) and READMEs in my own words | 15 | committed |
| When released | DABStep's new version: run Jack-v5 unchanged first, as an honest score on unseen questions; then improvement rounds on the data analyst, using the same loop | — | committed |
| Mar 29 – May 2 | After Spider: DABStep's new version when it's released (Jack-v5 unchanged first, then improvement rounds), with a Kaggle Playground competition until then. The lab repo stays a candidate for part of this slot, decided after Scout's requirements report | 5 | committed / flex |
| May 3 – Jun 30 | Deploy, monitor and A/B test (MLIP materials); Jack's recruiter side; public URL by June 30 | 8 | committed |
| Jul – Aug | Buffer, public posts and a portfolio pass, before applications open | — | |

**Modal track, 2 hours a week** (both use Modal, so they share the setup):

| Order | Task | Status |
| --- | --- | --- |
| 1 | Rework the A3 walkthrough notebook, re-learning the Modal setup by explaining it (A2 reworked Dec 8, A1 Dec 12) | committed |
| 2 | A3's cloud-walker notebook, from the Modal journals (A3, and CS336's) | committed |
| 3 | SmolOCR, from Phase 0 (setup) to the first paid runs, budget cap USD 350, ending with its own cloud-walker notebook | committed |

Not on this track but also on Modal: CS336 Track 3 (Dec 19–20, USD 156.10 of its own USD 300 cap). Its journal, `cloud-walker-Modal.md` in the CS336 repo, feeds the cloud-walker notebooks too.

**SideKick, about 2 hours a week** (added Dec 21):

| Order | Task | Status |
| --- | --- | --- |
| 1 | SQL report on synthetic panel events, by Jan 11 | committed |
| 2 | MIND-small benchmark, after Jan 11: how much training data does a learned ranker need to beat a fixed score? | planned |
| 3 | The same comparison on KuaiRec | planned |

Also alongside the BaseAgent sessions: Scout Phase 4, then Phase 5 (the requirements report, results by Mar 15) and, in December, the lab inventory and resume bullets.

Every task gets its own folder in [`showcase/`](https://github.com/xqzr2000/Russells_BaseAgent) in the BaseAgent repo: what the task was, what we built so the agent could do it, and the results, with a build log that links them all.

---

## 4. "No, seriously, did you write the code?"

Writing the core functions by hand would turn a six-week tour of the LLM and agent stack into six months on two or three functions. For a data science major aiming at a "do-it-all" role, **breadth plus judgement** beats being able to rebuild a GRPO trainer from memory. My TypeScript experience taught the same lesson: when I write everything myself in an unfamiliar area, one blocker stops the whole project.

The important part:

> The issue isn't who types the code. **It's whether anything proves I understood it.**

I start and drive these projects, and I go back and forth with the agent a lot and do plenty of editing myself (the commit history in each repo shows it). But the agent writes most of the code and the explanations. So the fix isn't "write it yourself." It's **checking my understanding in ways that don't involve writing code**: the Predict, Work-it-by-hand and In-my-words cells in each companion notebook. For the agent work, the proof is `showcase/` in BaseAgent: for each task, what broke, what I decided to change and why, and how I measured whether it helped.

### Where writing code myself still matters

- **Data science interviews.** These usually include live SQL, pandas and statistics with no AI help. That's my home domain, it's tested directly, and it's where getting stuck would cost me an offer. A small separate practice track, 20–30 minutes a few times a week, does more for the hiring goal than hand-writing LLM code. SideKick's SQL practice notebook is the first piece of it.
- **Debugging when the agent goes in circles.** I've done this well already: I caught the dead-server retry loop in A1 and the stalls in A3. Reading code and diagnosing failures is part of the whole project experience.

The split: **agents write the LLM and agent code, I own the decisions and the checks, and I keep my data science fundamentals sharp by hand.** That's the do-it-all profile: I design the experiments and judge the results, and agents build what I specify.
