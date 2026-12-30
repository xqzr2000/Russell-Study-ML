# Building for a World That Is Changing

*December 30, 2026 · A reflection on SideBuySide, BaseAgent, and learning to work as "we".*

**Projects:** [SideBuySide](https://github.com/xqzr2000/SideBuySide_Blitz) · [Russell's BaseAgent](https://github.com/xqzr2000/Russells_BaseAgent) · **Earlier reflection:** [Mario_Ops](Mario_Ops.md)

> I use "I" for my own decisions and learning. "We" is me and a team of agents: ChatGPT, Codex, Claude, Antigravity and the Gemini-powered Colab agent.

## 1. The lesson from SideBuySide

When we started SideBuySide in September 2026, we were excited. We wanted to break down the walls between retailers, put products from different stores on one shelf, and help people decide with an AI shopping companion.

We built it, put it live, and tried what we had made. It worked, but the excitement was gone. In use, it was a list of bookmarked shopping links.

Meanwhile, general-purpose agents were learning to browse any store and compare products by themselves. They were moving into the very problem SideBuySide was designed to solve.

That raised an uncomfortable question: were we building for today's world, or for the internet as we understood it ten years ago?

**We had built something that worked. That didn't mean we had built something people would need.**

The site is now down and the project is archived. The [SideBuySide README](https://github.com/xqzr2000/SideBuySide_Blitz#reflection-december-2026) has my thoughts on where the web may go from here. This page is about what the lesson did to my own plans, because it didn't stop at e-commerce.

## 2. Am I preparing for yesterday's job market?

**If we shouldn't build a shopping service around assumptions from 2015, why should I prepare for the job market using assumptions from 2015?**

I have put a lot of effort into learning statistics, programming, machine learning and AI. The traditional goal is to do the work independently: write the code, analyze the data, build the models, deploy them and keep them running.

But agents can already do parts of that work. They write Python and SQL, explore datasets, train models, run experiments and draft reports. They are far from perfect, but the direction is hard to ignore.

So I had to ask something more fundamental:

**What does it mean to become a data scientist or an AI engineer when agents can do so much of the technical work we are training to do?**

## 3. BaseAgent: putting the question to work

BaseAgent, which we started in October 2026, became my practical way of exploring that question.

Instead of treating my data science training as skills that only I can carry out by hand, I wanted to see if I could turn it into a working system. Could we build an agent that does data science tasks? Could we give it tools, guide its methods and improve it through experiments? And could we tell whether the improvement was real?

The last question turned out to be the hardest. On the Spider 2.0-Lite benchmark, our agent went from **78% to 89%** on the questions we worked with. On questions about databases it had never seen, [the gain did not show](https://github.com/xqzr2000/Russells_BaseAgent/tree/main/showcase/03-spider). With only the first number, I would have told a much better story than the evidence supports.

Another time, the agent solved a question step by step on screen, and its own cross-check agreed with its answer. [The answer was still wrong](https://github.com/xqzr2000/Russells_BaseAgent/tree/main/showcase/04-lessons). It had made one choice about dates and never mentioned it.

**Producing an answer is not the same as producing a trustworthy analysis.** Someone still has to understand the statistics, the code and the data well enough to notice when something is off.

So my education hasn't become irrelevant. It is becoming the foundation for designing, evaluating and improving the agents that do the work. The next step for BaseAgent follows from that: teaching it how I judge laboratory data, and measuring what that adds.

## 4. Learning to work as "we"

I used to think that becoming a capable developer meant doing almost everything myself: writing all the code, configuring every environment, mastering the cloud, debugging every problem and documenting every decision.

Working with agents showed me another way. I began to think of us as **"we", a team working toward the same project goals.**

I don't mean that agents are human, or that they can answer for the result. That part is mine. I bring the direction and the judgment. The agents write most of the code, find their way around unfamiliar frameworks, run cloud command-line tools, investigate errors, and turn my scattered thoughts into a plan.

This changed how I learn. I don't need to memorize every cloud command before I try the cloud. I can work with an agent, look at the commands, understand what they do and learn from what happens.

**I no longer wait until I know everything a project needs. I start building, learn alongside the agents, and deepen my understanding through the work.**

### Collaboration is more than delegation

Working this way also taught me that speed is not correctness. Agents misunderstand requirements, introduce bugs, misread results, and explain things convincingly without enough evidence.

In our [Qwen4 project](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100), independent reviews caught [an error in an architecture diagram](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/main/agent-handoff/README.md#how-a-correction-travels-from-colab-to-github) and [mistakes in how we counted tokens and read the cache results](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/main/results/m4_review/README.md). We corrected them and kept the record.

Over time, our process became:

**Plan → Review → Implement → Experiment → Validate → Correct → Document → Publish**

My role is not to ask for something and accept whatever comes back. I set the goals, question the assumptions, weigh the trade-offs, and decide when a result is good enough, or when to stop.

The agents let me take on more ambitious projects. They don't replace my own understanding. If anything, the more capable they become, the more my critical thinking matters.

## 5. Rethinking what an engineer does

I no longer believe I have to be the coder who personally implements every part of every system.

I still want to read code, debug problems, design experiments and evaluate technical decisions. I still practise Python, SQL and statistics by hand, because that is my home domain. But I see these skills more and more as the foundation for something broader: finding a problem worth solving, designing a practical solution, coordinating the agents, and checking that the result can be trusted.

Perhaps the data scientist of the future will spend less time running every analysis, and more time designing the workflow, verifying the conclusions and deciding what the evidence means. Perhaps the AI engineer will build and coordinate teams of specialized agents.

I don't know exactly how these jobs will change. I also don't want to assume that everything agents can demonstrate today is reliable enough for professional use. But I'm convinced that learning to work well with them deserves a central place in my own learning.

## 6. What I carry forward

- **SideBuySide taught me to question what is worth building.** Even a product that works can rest on assumptions the world has already left behind.
- **BaseAgent taught me to rethink what technical expertise can become.** What I know about data science can go into building and evaluating systems that do the work, not only into doing the work myself.
- **Working as "we" taught me to rethink how I work.** I can do more when my curiosity, understanding and judgment meet what the agents can build and research.

The challenge is not to become dependent on agents without understanding what they do. I want to keep strong foundations and stay open to new ways of using them. I want to build things that solve a real problem, not just show that I can use a tool. And I want to keep learning where agents extend what I can do, and where human expertise is still essential.

**My goal is no longer to become someone who can do everything alone. It is to become someone who understands what needs to be done, knows how to make it happen with the right tools and collaborators, and can take responsibility for the result.**

That may be the most important thing these projects have taught me so far.
