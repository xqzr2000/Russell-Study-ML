# Mario_Ops — So Many First Times

*December 18, 2026 · A reflection on my first reinforcement learning project and the journey from notebooks into AI engineering.*

**Project:** [Mario_Ops](https://github.com/xqzr2000/Mario_Ops) · **My original study notebook:** [Understanding Mario](../understanding_Mario_first_half.ipynb) · **Cloud learning journal:** [Cloud-Walker: AWS](https://github.com/xqzr2000/Mario_Ops/blob/main/Mario_AWS/docs/cloud-walker-AWS.md)

> *Russell's favourite, 心头好 — so many first times with this project.*

This is my personal learning reflection, not another technical README. The [Mario_Ops repository](https://github.com/xqzr2000/Mario_Ops) holds the implementation, data, videos, experiments, and commands. Here I want to remember how my understanding changed, what surprised me, and why I decided to call the project complete.

## 1. A dream that seemed out of reach

When I started Mario_Ops, training an AI model to play a video game seemed like a far-fetched dream. I wasn't sure I had the programming skills to do it.

I had previously learned convolutional neural networks using TensorFlow 2, and I initially thought this would be just another CNN project. I started with PyTorch's [Mario reinforcement learning tutorial](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html). Much of the initial code came from that tutorial. I wasn't trying to invent a new algorithm; I wanted to understand one well enough to run and improve it myself.

The first conceptual surprise was the output of the network. In image classification, I was used to thinking about class probabilities. Here the network produced **Q-values**: estimates of the future reward associated with choosing each action in the current situation. The agent was not classifying a Mario screenshot. It was using a stack of recent frames as an observation of a changing environment, choosing an action, and learning from what happened next.

I learned why the target network, replay buffer, action choices, rewards, and exploration schedule matter. The CNN was only one piece of a much larger loop.

That was my first shift in perspective: **from recognizing patterns in data to learning decisions through interaction with an environment.**

### Before the first flag

I recommended the PyTorch Mario tutorial to my study group, and then we found it didn't work. I started fixing it little by little around May, and kept track in a notebook so the group could follow. That became [Understanding Mario](../understanding_Mario_first_half.ipynb).

First I had to get the game running on my own PC. I fixed gym and learned to pin library versions with pip. The first failure we ran into was a mismatch in the inputs. The NES has 256 possible button combinations, and a wrapper cuts them down to a small set, such as 7, 5 or the tutorial's 2. The network needs exactly one output for each. When the two didn't match, the program crashed. So I explained the sets in the notebook, and made my own set of 3.

I took the tutorial's agent apart and rebuilt it one class at a time, to learn subclassing in PyTorch. That work is in the notebooks. Where it turns into standalone `.py` files, ChatGPT wrote them.

Then Colab kept crashing during training. I thought the T4 was too weak. I didn't even know how to check Colab's stats. When I learned how, I saw the T4 was idle most of the time and the system RAM was full. I talked the code through with ChatGPT, and we changed the saved frames from floats to integers, a quarter of the size. That kept the project alive. It also showed me the real bottleneck was the game simulation, which led to the 64-vCPU plan for AWS.

Even keeping a run alive for 10 hours was something to learn: `caffeinate -i` on a Mac, a looping video on Windows.

In July, Mario reached the flag. I call that notebook the first half. The second half became my Cloud-Walker series.

## 2. The first flag was already enough

Getting the tutorial to run and getting Mario to learn turned out to be very different problems.

The replay buffer kept consuming memory until Colab terminated the session. Training was slow, the exploration schedule needed work, and a disconnected runtime could erase hours of effort. I replaced the replay structure with a preallocated buffer, adjusted exploration, and saved resumable checkpoints on Google Drive.

The trained checkpoint ultimately represented about **18 hours of training, 18,800 episodes, and 4.36 million environment steps** on Colab. On July 14, 2026, I recorded my first flag run from a model I had trained myself.

[See the Colab results and released checkpoint](https://github.com/xqzr2000/Mario_Ops/tree/main/Mario_Colab).

I was already happy to call the project complete. At the beginning I didn't believe I could do this at all. Fixing the memory problem, finishing the training, and seeing Mario reach the flag were more than I had originally hoped for.

Everything after that was an extension of a goal I had already achieved.

## 3. Leaving Jupyter: Codespaces, containers, and AWS

Much of my earlier machine learning work lived in TensorFlow and Jupyter notebooks. Mario_Ops was the project that pushed me outside that familiar environment.

I moved into GitHub Codespaces and built my first development container. I began learning how Python dependencies, a Linux environment, source code, and containers fit together. Then I decided to try AWS.

That opened another list of firsts: AWS CLI, EC2, IAM, Systems Manager, ECR, remote terminals, and `tmux`. I learned to distinguish the machine where I was controlling a deployment from the machine actually running the work. I also learned that finishing a cloud experiment means preserving the results **and** stopping the resources that continue to cost money.

On August 5, 2026, I launched an EC2 CPU builder, built and ran the Docker image, completed a **20-episode smoke test using two parallel emulators**, pushed the image to ECR, and cleaned up the instance. That was real cloud deployment experience, even though it was not a long training run.

[The AWS journal](https://github.com/xqzr2000/Mario_Ops/blob/main/Mario_AWS/docs/cloud-walker-AWS.md) records what I actually executed, the permissions and setup issues I encountered, and which parts of the planned architecture remain untested.

The larger 64-vCPU experiment, GPU-based AWS training, and live S3/CloudWatch integration were **not** completed. I don't want to present code or plans as proof of an experiment I haven't run.

I eventually called these infrastructure experiences **Cloud-Walker** and continued the learning journey with Modal Labs. AWS helped me understand what sits underneath a cloud abstraction; Modal gave me another way to think about getting useful ML work done without managing every layer myself.

This stage wasn't so much a new lesson in reinforcement learning as a lesson in **engineering the environment around the model**.

## 4. The idle T4 and the beginning of experiment-driven engineering

One of the most useful discoveries came from a performance measurement: my Colab T4 GPU was mostly idle.

I had expected that training a neural network would primarily be a GPU problem. But the small Double DQN didn't keep the GPU busy. The CPU-bound NES emulator was limiting how quickly the agent could collect new experiences.

That changed the question from *What faster GPU should I use?* to *What part of this system is actually slowing training down?*

It led me to design a parallel-environment training loop with multiple CPU emulator workers and batched learning. The AWS implementation supports that architecture, but I have not yet measured how it scales to a 64-vCPU instance. I don't need to pretend the scaling result exists to value the lesson.

**Profile first. Identify the bottleneck. Then design the experiment.**

This was one of the first times I felt I was moving from following instructions toward making my own engineering decisions.

## 5. From a trained agent to an agent harness

Later I extended Mario_Ops in a very different direction.

Instead of training another Double DQN, I wanted to see how far a general-purpose vision-language model could get on its **first life**, with screenshots, a few game measurements, and controller inputs—but no Mario-specific training run.

That introduced me to the engineering of an **agent harness**. I had to connect an emulator to model API calls; choose what observations to provide; ask for structured action plans; execute those plans; measure what actually happened; and save enough evidence to understand a failure.

The earliest model attempts were disappointing. None reached the flag. Watching them make mistakes convinced me that perhaps the harness needed to be smarter.

I tried to improve the design rather than simply give the model more chances. The later V3 harness provided a measured movement log and six editable **in-game notes**. The model could write down what it learned about jumps, landings, or controls, read those notes on its next decision, and revise them during that life.

These were notes carried by the harness, not changes to the model's weights. They disappeared when the game ended. At the time, I thought this mechanism might be the final improvement that made the project successful.

## 6. Astra challenged the explanation I liked most

Then GPT-6.3 Astra reached the flag.

After the early successes, I was tempted to credit the new in-game notes. Some of the notes were genuinely useful to read, and it looked as though the model was learning practical tricks during play.

But that was an explanation, not evidence.

I compared V2 and V3, V3 with and without notes, and two smaller vision models using the same V3 harness. Across **21 controlled games**, Astra reached the flag **5 of 9** times; the two smaller models reached it **0 of 12** times.

[Read the experiment table, limitations, and run records](https://github.com/xqzr2000/Mario_Ops/blob/main/Mario_OpenAI/README.md#21-more-games-is-it-the-notes-or-the-model).

The samples were small. They do not prove that harness design or notes never help. But they gave me **no convincing evidence that the notes improved Astra's completion rate in these trials**. The difference in observed outcomes between Astra and the smaller models was much larger.

This was a turning point for me. I had built something I believed mattered, then collected evidence that challenged my own explanation.

Astra already had powerful broadly learned visual and reasoning capabilities. It had not learned Mario by repeatedly training on my level, as the Double DQN had. The experiment made me appreciate what a general-purpose model can bring to a task it has never practiced in that particular environment.

I also learned to be more careful with success stories: a clever-looking mechanism is not necessarily the reason a system works.

## 7. The small model still has an advantage

The other surprise was that Astra's impressive ability did not make the Double DQN obsolete.

The small, task-specific Double DQN could choose an action in a fraction of the time allowed by the game. Astra's calls took several seconds each. The emulator had to pause and wait, so its recorded gameplay looked smooth even though it could not operate the game live under this harness.

The Double DQN was trained for this narrow task and has not been shown to generalize to another game or level. Its overall flag rate for the released checkpoint also hasn't been formally measured. So I wouldn't call it universally accurate, or assume it simply memorized every move.

Still, the comparison taught me that **model capability and deployment suitability are different questions**.

A specialized model can be efficient enough for a tight control loop or an edge device. A general-purpose model can bring flexible perception and reasoning to unfamiliar problems, but latency, cost, and reliability can make it a poor fit for real-time control.

I can imagine systems that use both: a powerful model for higher-level understanding or planning, and a smaller model for quick, repetitive actions. The idea also makes me curious about robotics, where reacting to the physical world comes with even stricter constraints.

I started the project thinking that a bigger or more capable model should simply be better. I ended it with a more interesting question: **better for which job, on what hardware, at what cost, and with what response-time requirement?**

## 8. Why I am calling Mario_Ops complete

I could keep improving Mario_Ops. I could run the 64-vCPU experiment, tune the Double DQN, test another model, or design V4 of the harness.

But each stage has already taught me what I set out to learn.

- **Colab** gave me my first working reinforcement learning model and a deeper understanding of PyTorch and Double DQN.
- **Codespaces and AWS** moved me from notebooks into containers, cloud tools, and deployment discipline.
- **Mario_OpenAI** taught me about agent harnesses, model interfaces, experiment design, and the danger of mistaking an appealing explanation for a demonstrated effect.

The first flag could have been the ending. The AWS deployment could have been another ending. Astra and the controlled comparisons finally made the ending feel complete.

The results did not establish that a harness could never help. They told me that **another harness change was no longer the most valuable next experiment for this project**. The model comparison, not another feature, answered the question I was most interested in.

If I later need to demonstrate large-scale AWS execution to an employer, I can return with a specific hypothesis, a bounded budget, and a measurable outcome. Until then, that work is deferred rather than an unfinished requirement for closure.

Knowing when to stop is becoming part of how I think about engineering. A project doesn't have to exhaust every possible improvement before the learning has been worth it.

## 9. What I carry forward

Mario_Ops began as something I didn't believe I could accomplish. It became my first reinforcement learning project, my introduction to PyTorch, my first devcontainer and Codespace, a first hands-on AWS deployment, and a place to practice designing and evaluating an agent harness.

It also changed how I approach technical work. I became more comfortable understanding and adapting code I hadn't originally written, debugging the whole system rather than just a model, designing experiments around bottlenecks, and changing my mind when a comparison didn't support my hypothesis.

This is where I began moving from **studying machine learning** toward **engineering data science and AI systems**.

I want to bring those lessons into the rest of my portfolio: applied data science, useful agents, measurable outcomes, and systems I can explain honestly to future employers—including EA, Amazon, and health authorities.

The code and experiment records belong in Mario_Ops. This reflection belongs with my learning notes, so I can return to it, revise it, and compare it with what I learn next.

*So many first times with this project. It's still one of my favourites.*
