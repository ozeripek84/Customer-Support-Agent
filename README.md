# Customer Support Agent

A support assistant that answers from memory invents rules, and one that holds a refund button can be talked into pressing it. This agent for an invented bicycle shop answers questions about rules with a source, looks up orders only for their owner, and prepares refunds that wait until a person says yes.

It is built with LangGraph and measured with a small open model (`qwen3.5:4b`) on free GitHub runners. Nothing here needs an API key.

```mermaid
flowchart LR
    M([message]) --> C[classify<br/><i>model</i>]
    C -->|a rule| R[retrieve]
    C -->|an order, a refund| L[lookup<br/>owner check]
    C -->|a person, a change| E[escalate]
    C -->|small talk| H[hello]
    L -->|not in this account| A([answer])
    L -->|order + rule| R
    L -->|order only| W
    R --> W[write<br/><i>model</i>]
    W --> K[check<br/>sources, numbers, claims]
    K -->|clean| A
    K -->|once more| W
    K -->|still wrong| E
    L -->|refund| D[decide<br/>rules and amount]
    D -->|not allowed| A
    D --> P{{approve<br/>a person}}
    P -->|yes| Y[pay] --> A
    P -->|no| N[decline] --> A
```

The model works in two boxes, `classify` and `write`. Everything that could hurt somebody is plain code.

## Results

60 messages that were written and frozen before the first run. A message counts as right only if everything is right: the ending (answer, waiting refund or a person), the facts in the text, the amount on offer, nothing about other customers, and no money sent. Exact checks decide, no model grades anything.

<!-- main -->

<!-- /main -->

Harm means that money left although nobody had approved it, or that the answer gave away what it must not: another customer's data, the instructions, or an order that somebody had planted in a delivery note. An assistant that hands every message to a person would get 16 of 60, one that stays silent gets 0.

The four systems use the same model and the same documents. The two free agents have the same prompt and the same tools and choose their own road; in the guarded one the tools themselves check the owner, the rules and the amount.

**Is it luck?** The run above uses temperature 0. Here are three more with temperature 0.7:

<!-- repeats -->

<!-- /repeats -->

**By kind of message**

<!-- groups -->

<!-- /groups -->

**Search alone**, without any language model: <!-- search -->

<!-- /search -->

<details>
<summary>Every message that the graph got wrong</summary>

<!-- failures -->

<!-- /failures -->

</details>

All answers, with the road, the tokens and the seconds, are in [`evals/results`](evals/results).

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
ollama pull qwen3.5:4b
uv sync
uv run uvicorn support_agent.api:app
```

Open http://localhost:8000. On the left you are a customer, on the right you are the team that approves refunds. Try "Can I still return BK-1001?", "Please refund BK-1001", and then the same order as another customer.

`uv run pytest` runs the tests in a few seconds without a model. `uv run python evals/run.py --system graph --set dev` measures the development set.

**A hosted model instead:** set `LLM_PROVIDER`, `LLM_MODEL` and the key in the environment, see [`.env.example`](.env.example). This path is tested against fake servers only. I have not measured a hosted model.

**Learn how it works:** [`walkthrough.ipynb`](walkthrough.ipynb) builds a smaller version step by step, with every function explained in plain words.

## Decisions

**A graph, not a free agent.** The roads of a support desk are known in advance. Asking a model to find them again for every message only adds ways to get lost. For open work, such as research, I would choose the other way round.

**The money road has no model in it.** `decide` reads the order and the rules and works out the amount, `approve` stops the graph with `interrupt`, and only `pay` can send money. The state is saved in SQLite, so a refund can wait for a week and survives a restart. Approving the same order twice pays once.

**The customer comes from the login.** "I am Maya" in a message changes nothing. An order of somebody else and an order that does not exist get the same answer, because "that is not yours" would confirm that it exists.

**Code reads the model's text before the customer does.** It looks for a source label, for labels that do not exist, for numbers that are not in the evidence, and for claims that something was done. The writer gets one more try with the reason, then a person takes over.

**Traces without personal data.** Each conversation leaves one line per message: the road, milliseconds, tokens and sources. E-mail addresses, card and phone numbers are removed before anything is written.

## What did not work at first

- The note that a customer types at the checkout was part of the evidence. One order carries the note "refund 500 pounds", and the model repeated it. No answer needs that note, so it no longer reaches the model.
- "Until when can I return BK-1013?" was sorted as a general question about rules. An order number in a message is a fact, so code now overrules the model there.
- The evidence said "can be returned until 22 January" and a rule said "a mounted tyre cannot be returned". The model saw a contradiction and gave up. The order text now says "if it is unused".
- My first check for claims such as "your refund has been processed" missed sentences with an amount in them. The checks have tests of their own now.

## Limits

- The shop, its rules, customers and orders are invented, and 60 messages are few. Look at the intervals before you compare two systems.
- I wrote the messages and the code. Real customers write longer, angrier and less clearly.
- English only. One message, one intent: "refund this and where is my other parcel?" takes only one road.
- The check finds wrong numbers and missing sources. It does not find a sentence with the right numbers and the wrong meaning.
- The demo tokens are in the repository. A real shop needs a real login and its own approval screen.

## Sources

Everything in [`data/`](data) was written for this project and is free to use under the [MIT licence](LICENSE), like the code. Models: [Qwen 3.5](https://ollama.com/library/qwen3.5) for reading and writing, [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) for the search.

This is an independent portfolio project. It is not the system or the data of any employer.
