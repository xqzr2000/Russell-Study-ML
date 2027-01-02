# Policy (π) Notes: What Chooses the Next Action

*Written January 2, 2027. Checked against the Mario_Ops and BaseAgent repositories on the same day.*

These notes started with an old lecture. I went back to the first class of [CMU 11-711, Advanced NLP](https://cmu-l3.github.io/anlp-spring2026/), where sentiment analysis is done with hand-written rules, and it cleared up something that had confused me about agents: how can a system with no LLM in it still have a "policy"?

Numbers about my projects come from their repositories. Where a sentence is our own reading rather than something we measured, it says so. As in my other notes, "I" is for my own decisions and learning, and "we" is for work shared with the AI agents.

**The short version:**

> A policy chooses the action. A harness runs the loop around it. Rules, a trained network or an LLM can all be the policy.

---

## 0. Words Used in These Notes

| Term | Meaning here |
| --- | --- |
| **State / observation** | What the policy can see right now. Strictly, the state is the full truth and the observation is the part that is visible. |
| **Action** | What the policy can choose: press a button, call a tool, wait. |
| **Policy** `π` | Anything that turns what it sees into the next action. The word comes from reinforcement learning, not from "company policy". |
| **Environment** | The world that changes after each action: a game, a simulator, a database. |
| **Harness** | The code around the policy: it shows the state, runs the action and repeats. Section 6 covers why people draw its edge in different places. |
| **Scorer** | Separate code that decides whether the run went well. The policy never sees it. |

---

## 1. Two Jobs, Three Ways to Do Them

A **classifier** reads something and gives it a label. A **policy** reads a situation and picks an action. The difference is what happens next. A label changes nothing, but an action changes what the policy sees on its next turn.

Each job can be done in three ways:

| Job | Written by hand | Trained for this task | Pretrained LLM + prompt |
| --- | --- | --- | --- |
| **Classifier** (text → label) | The lecture's good/bad word list | The lecture's bag-of-words classifier | Asking an LLM "positive or negative?" |
| **Policy** (state → action) | A short `if` / `else` script | My Mario Double DQN | GPT-6.3 Astra playing Mario |

"Rule-based" says *how* a policy was made. It isn't what makes it a policy.

An LLM isn't a separate branch next to machine learning either. It is a neural network trained to predict the next token, so it sits inside ML. Hand-written rules are the part outside, because nothing in them is learned from data. What is new about the LLM is that one trained model can do either job when the prompt changes.

### How we got here

In traditional programming, an engineer writes the rules by hand: if this, then that. This works when the situations can be listed. As they multiply, or when the rule is hard to put into words, we use machine learning: a model learns the pattern from examples or rewards instead. Nobody can write the `if` that recognizes a cat in a photo, yet a CNN trained on enough labeled photos can do it very well.

Early Siri and Alexa combined both. Machine learning worked out what you were asking for, but people had decided in advance which requests existed and what each one did. Outside that list, they seemed dumb. ([Amazon's paper on the Alexa Skills Kit](https://arxiv.org/abs/1711.00549) and [Jurafsky and Martin's chapter on these systems](https://web.stanford.edu/~jurafsky/slp3/K.pdf) describe the design.)

Most of those models were narrow: one model for one job. An LLM is also a machine learning model, but it is pretrained on broad text, so one model can attempt many jobs from a prompt, from playing Mario to answering questions about a database. Attempting isn't the same as being reliable, so we still test it, and we still use rules where the situation is clear. That testing is called evaluation, and it is a large part of AI engineering. In [CMU 11-768 Assignment 2](https://github.com/xqzr2000/cmu-11-768-assignment-2), I worked on a validator that judges an agent's charts, and measured how often the validator itself was right. Evaluation doesn't make an LLM more reliable on its own. It shows where the LLM fails, so we can fix that and measure again.

Each step added a tool. It didn't replace the one before. BaseAgent uses an LLM to choose the next action and hand-written rules to check its answers (section 5).

---

## 2. The Lecture: Sentiment With and Without Learning

The [rule-based notebook](https://github.com/cmu-l3/anlp-spring2026-code/blob/main/01_intro/rule_based_classifier.ipynb), by Graham Neubig, scores a movie review in three steps:

1. Count words from a short "good" list and a short "bad" list.
2. Score = good words − bad words + 0.5.
3. Above zero is positive, below zero is negative, exactly zero is neutral.

The 0.5 is a starting bias, and it has a side effect that is easy to miss. Word counts are whole numbers, so the score can never be exactly zero. **The starter version never answers "neutral".** We ran it to check:

| On the 1,101 dev reviews | Positive | Neutral | Negative |
| --- | --- | --- | --- |
| True labels | 444 | 229 | 428 |
| Starter rules answered | 1,074 | 0 | 27 |

Its accuracy is 42.1%. Answering "positive" every time would get 40.3%. So the rules add very little until someone improves them, and the score alone doesn't tell you that. Looking at the answers does.

It also calls "this was not good" positive, because it sees the word "good" and has no rule for "not".

The [second notebook](https://github.com/cmu-l3/anlp-spring2026-code/blob/main/01_intro/trained_bow_classifier.ipynb) learns a weight for every word from labeled reviews and reaches 57.8% on the same dev set. A [later class](https://github.com/cmu-l3/anlp-spring2026-code/tree/main/07_icl_prompting) asks a small LLM to do the job with a prompt. It shows examples but no accuracy, so the three can't be ranked from the course material alone.

---

## 3. One Harness, Many Policies

This is the part that confused me. When several scripts run in the same system, why aren't they several harnesses?

Because only one piece changes. Here is a made-up parcel desk. A parcel is due on day 2. The desk can wait, chase the carrier, close the case, or report the parcel missing. The whole thing runs as it is, with no LLM:

```python
DUE, LAST_DAY = 2, 5
CASES = {"on time": 1, "late": 4, "lost": None}      # the day each parcel arrives

# --- four policies: state in, action out ---
def careful(s):
    if s["arrived"]:                                 return "close"
    if s["day"] == s["last_day"]:                    return "report_missing"
    if s["day"] > s["due"] and not s["chased"]:      return "chase"
    return "wait"

def close_everything(s):  return "close"
def chase_everything(s):  return careful(s) if s["chased"] else "chase"
def wait_then_claim(s):   return "close" if s["day"] == s["last_day"] else "wait"

# --- one harness: the same loop for all of them ---
def run(policy, arrives):
    day, chased, log = 0, False, []
    for _ in range(20):                              # step limit
        arrived = arrives is not None and arrives <= day
        action = policy({"day": day, "due": DUE, "last_day": LAST_DAY,
                         "arrived": arrived, "chased": chased})
        log.append((day, action))
        if action in ("close", "report_missing"):
            break
        if action == "chase":
            chased = True
        else:
            day += 1
    return log

# --- one scorer: it knows when the parcel really arrived ---
def passed(log, arrives):
    end_day, end = log[-1]
    really_here = arrives is not None and arrives <= end_day
    was_late = arrives is None or arrives > DUE
    chase_days = [day for day, action in log if action == "chase"]
    chased_right = len(chase_days) == 1 and chase_days[0] > DUE if was_late else not chase_days
    return (end == "close") == really_here and chased_right

for policy in (careful, close_everything, chase_everything, wait_then_claim):
    results = {name: passed(run(policy, day), day) for name, day in CASES.items()}
    print(f"{policy.__name__:17}", sum(results.values()), "of 3", results)
```

The results:

| Policy | Score | What it does wrong |
| --- | --- | --- |
| `careful` | 3 of 3 | Nothing |
| `close_everything` | 0 of 3 | Closes before anything arrives |
| `chase_everything` | 0 of 3 | Chases parcels that aren't late |
| `wait_then_claim` | 1 of 3 | Never chases, then says all is well |

There is one `run`, so there is **one harness**. There are four functions that fit in its slot, so there are **four policies**. If each had its own harness, their scores couldn't be compared.

```mermaid
flowchart LR
    E["Environment<br/>(game, simulator, database)"] -->|"what is visible now"| P{"Policy slot<br/>state → action"}
    P -->|"one action"| E
    R["Rules"] -.-> P
    N["Trained network"] -.-> P
    L["LLM + prompt"] -.-> P
    E -->|"record of the run"| S["Scorer"]
```

An LLM would go into the same slot: turn the state into text, send it with a prompt, and read the action out of the reply. `run` and `passed` wouldn't change.

### Why rules can work at all

The harness hands over clean fields: `day`, `due`, `arrived`. Someone has already done the reading, so `day > due` is enough. If the only input were an email saying "the driver says maybe Friday", these rules would have nothing to compare. Reading messy input is where a trained model or an LLM earns its cost.

### Why write bad policies on purpose?

Three of the four are wrong by design. They aren't there to compete. **They test the scorer.**

- If `close_everything` scored well, the scorer would be rewarding speed and not correctness.
- If `chase_everything` scored well, it would be ignoring needless alarms. The on-time parcel is there to catch that.
- `wait_then_claim` passes the on-time case by doing nothing useful. An easy test case can't tell a good policy from a lazy one.

And `careful` getting 3 of 3 shows that the cases can be solved. It doesn't show that rules beat an LLM: the rules and the cases were written together.

---

## 4. Mario: Different Policies, Same Level

[Mario_Ops](https://github.com/xqzr2000/Mario_Ops) has all three kinds of policy playing World 1-1.

| | Rule bot | Double DQN | GPT-6.3 Astra |
| --- | --- | --- | --- |
| **Made by** | About 20 lines of hand-written rules | About 18 hours of training | Pretraining, then a prompt. No Mario training |
| **Sees** | Exact numbers from the game's memory: where enemies are and how soon they touch Mario | 4 small grayscale frames | Up to 3 color screenshots, plus position, timer and notes |
| **Chooses** | Run, or jump when something is close | 1 of 2 buttons, every 4 frames | A plan of up to 4 timed button presses |
| **Code** | [`check_oracle`](https://github.com/xqzr2000/Mario_Ops/blob/main/Mario_OpenAI/gamingagent/selftest.py) | [`act`](https://github.com/xqzr2000/Mario_Ops/blob/main/Mario_AWS/mario_agent/mario_agent.py) (the AWS version, with 7 buttons) | [`openai_agent.py`](https://github.com/xqzr2000/Mario_Ops/blob/main/Mario_OpenAI/openai_agent.py) |

**The rule bot** is the parcel desk again. Its [README](https://github.com/xqzr2000/Mario_Ops/blob/main/Mario_OpenAI/gamingagent/README.md) says it clears the level, and it can do that because it reads clean numbers, not pixels. We wrote it as a check on the code that reads those numbers, inside a harness that is now parked. It isn't one of the results below.

**In the Double DQN, the network isn't the whole policy.** The network estimates a Q-value, the future reward, for each button. The policy is the rule on top: usually press the button with the highest value, and once in a while press a random one. That small randomness matters. With none at all, Mario once pushed against a pipe for 2,005 steps, so evaluation uses a random button 2% of the time.

**One harness had a second policy hidden inside it.** In the V2 harness, when Mario was stuck for three decisions in a row, a fixed script took over and pressed the buttons with no model call. In one of the games that reached the flag, that script climbed the final staircase. So a V2 flag isn't purely the model's. V3 removed it.

### Two experiments, one change at a time

The [21 controlled games](https://github.com/xqzr2000/Mario_Ops/blob/main/Mario_OpenAI/README.md#21-more-games-is-it-the-notes-or-the-model) asked two different questions:

| Question | Held still | Changed | Flags reached |
| --- | --- | --- | --- |
| Does the harness matter? | Astra | V2 / V3 with notes / V3 without notes | 2 of 3 / 2 of 3 / 1 of 3 |
| Does the model matter? | The V3 harness | Astra / two smaller models | 3 of 6 / 0 of 12 |

I was sure the in-game notes were the reason Astra won. The games didn't support that: the harness changes made no difference we could measure, and the model did. The samples are small, and the smaller models also ran at a lower thinking setting, though the project's token counts suggest that thinking time wasn't the reason.

---

## 5. BaseAgent: Same Model, Better Harness

[Russell's BaseAgent](https://github.com/xqzr2000/Russells_BaseAgent) looks at it from the other side. One class, [`BaseAgent`](https://github.com/xqzr2000/Russells_BaseAgent/blob/main/src/baseagent/core/agent.py), owns the loop: build the prompt, call the model, run the tools it asks for, add the results, repeat. Jack, the data analyst and the chess coach all inherit it. Each one mostly brings its own instructions and its own tools, which means its own way of choosing and its own list of possible actions.

For the data analyst, we kept the model fixed (GPT-6 Luna) and changed what was around it:

| Benchmark | First version | Last version | What it shows |
| --- | --- | --- | --- |
| [DABStep](https://github.com/xqzr2000/Russells_BaseAgent/blob/main/showcase/02-dabstep/RESULTS.md), 450 questions | 51.1% | 79.3% (two runs) | A large gain, on questions we had studied |
| [Spider 2.0-Lite](https://github.com/xqzr2000/Russells_BaseAgent/blob/main/showcase/03-spider/RESULTS.md), 45 dev questions | 78.3% | 89.4% | A gain on databases we had worked on |
| Spider 2.0-Lite, 90 held-out questions | 59.4% | 56.7% as scored, 62.2% after rerunning one crashed database | No gain shown on new databases |

The biggest DABStep step, 24.7 points, came with a written skill that explained how to match the rules. The last round worked differently. It didn't raise the number of questions the agent could get right at least once (365 both times), but it raised the number it got right in both runs from 323 to 349. Swapping in a model 13 times the price showed no gain on Spider's dev questions.

### Rules also live in the harness

A rule doesn't have to be the policy. It can be a guard around one.

- **The answer check.** The analyst's `submit_answer` is plain code. It refuses a doubtful answer once and says why. If the model sends it again, it goes through with a flag. The rule asks a question, and the model still decides.
- **The chess coach.** The model never decides chess facts. Moves come from [Stockfish, or a small search bot](https://github.com/xqzr2000/Russells_BaseAgent/blob/main/src/baseagent/agents/chess_coach/engine.py) when Stockfish isn't available. That is one slot with two policies, and neither is an LLM. The LLM does the teaching.

Guards need testing too. One of our checks refused correct answers because they were long. Another crashed on a held-out database and blocked all eight of its questions.

### Why Mario and BaseAgent don't contradict each other

In Mario, the model mattered and the harness didn't show an effect. In BaseAgent, the harness made a large difference on the questions we worked on.

Our reading: a harness can hand over information, give the model better tools and catch slips. It can't add a skill the model doesn't have. Timing a jump from a screenshot is a skill. Applying every matching row of a rule table is something the model could already do, just not every time.

---

## 6. Where Does the Harness End?

"Harness" is used in two ways, and mixing them up was half of my confusion.

| | **Test harness** | **Agent harness** |
| --- | --- | --- |
| **Wraps** | Any policy | An LLM |
| **Includes** | The loop, the environment, the tools, the log | The loop, prompt, tools, memory, skills, answer checks |
| **The prompt is** | Part of the LLM policy | Part of the harness |
| **Example** | The parcel desk's `run` | BaseAgent, Mario V3 |

Neither is wrong. They draw the line in different places. With the first meaning, the same model with a new prompt is a *new policy*. With the second, it is the *same model in a new harness*.

What matters is saying which one you mean, and then **changing one side at a time**:

- Keep the harness fixed to compare policies.
- Keep the model fixed to compare harnesses.
- After changing the harness, run every policy again. The old scores belong to the old harness.

Giving an agent new tools is a harness change under both meanings. An LLM may start using them straight away, because the tool list is part of what it reads. A rule script will ignore them until someone writes a new `if`.

---

## 7. One Level Down: The LLM Is a Policy Over Tokens

An LLM is also a policy on a smaller scale. The state is the text so far, and the action is the next token.

That is the sense used in my [post-training notes](Post_Training_Notes.md), and it is why reinforcement learning can train an LLM. In [CMU 11-768 Assignment 3](https://github.com/xqzr2000/cmu-11-768-assignment-3), the reward came from the finished task, and training pushed up the tokens that led to it. Mario's Double DQN and that model were both trained from rewards. One chooses buttons, the other chooses tokens.

---

## 8. Questions to Ask About Any Agent

| Question | Parcel desk | Mario Double DQN | BaseAgent's data analyst |
| --- | --- | --- | --- |
| What does it see? | Five clean fields | 4 grayscale frames | The question, files or tables, tool results |
| What can it do? | 4 actions | 2 buttons | Run Python or SQL, submit an answer |
| Who chooses? | `if` statements | Highest Q-value, sometimes random | GPT-6 Luna, with our instructions |
| Where did that come from? | A person | Rewards from the game | Pretraining, then our prompt and skills |
| Who says it went well? | `passed` | The game's reward, and the flag | The benchmark's own scorer |

---

## 9. Self-Check

1. Ten scripts run in the same loop with the same tools. How many harnesses, and how many policies?
2. Why can the starter sentiment classifier never answer "neutral"?
3. Why keep a policy that closes everything, when everyone knows it is bad?
4. In the Double DQN, what is the policy, and what is the network?
5. You keep the model and its prompt and add two tools. What changed, and can you compare the new score with last week's?
6. An agent scores well with simple rules. What does that tell you about the task before you pay for an LLM?

<details>
<summary><strong>Check answers</strong></summary>

1. One harness, ten policies.
2. Its score is a whole number plus 0.5, so it is never exactly zero, and zero is the only score that means neutral.
3. To test the scorer. If a policy that is known to be bad scores well, the scoring is broken.
4. The network estimates how good each button is. The policy turns those estimates into a choice: the best one most of the time, a random one now and then.
5. The harness changed. The scores aren't comparable until the other policies, or the old setup, are run again under the same conditions.
6. The inputs are probably already clean, and the rules cover the cases you tested. The LLM has to beat that score, or handle inputs the rules can't read, to be worth its cost.

</details>
