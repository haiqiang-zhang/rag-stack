---
title: RAG-Stack Source Code
has_children: true
nav_order: 2
---

# RAG-Stack source code

For an optimization run, the CLI reads the YAML configuration and the controller asks the optimizer for candidates. Each evaluation returns a quality score and performance information. The controller records the outcome and passes it back to the optimizer.

| Code | Responsibility |
| --- | --- |
| [CLI](https://github.com/haiqiang-zhang/rag-stack/blob/main/rag_stack/cli.py) and [controller](https://github.com/haiqiang-zhang/rag-stack/blob/main/rag_stack/controller.py) | Start and resume projects, dispatch evaluations, and record observations. |
| [Search space](https://github.com/haiqiang-zhang/rag-stack/tree/main/rag_stack/search_space) and [optimizers](https://github.com/haiqiang-zhang/rag-stack/tree/main/rag_stack/optimizer) | Compile configuration choices, propose candidates and update the search from their scores. |
| [Evaluator interface](https://github.com/haiqiang-zhang/rag-stack/tree/main/rag_stack/evaluation) | Register backends and collect quality results and execution traces. The pinned [RAG-Stack-Evaluator](https://github.com/haiqiang-zhang/RAG-Stack-Evaluator) implements the static backend. |
| [RAG-CM](https://github.com/haiqiang-zhang/rag-stack/tree/main/rag_stack/cost_model) | Predict serving performance from the resolved pipeline, execution trace and target hardware. |
| [FastAPI server](https://github.com/haiqiang-zhang/rag-stack/tree/main/rag_stack/server) and [web client](https://github.com/haiqiang-zhang/rag-stack/tree/main/apps) | Serve project state and results to the browser. |
| [Test suite](https://github.com/haiqiang-zhang/rag-stack/blob/main/tests/README.md) | Run host tests by subsystem. Evaluator-specific tests live with their provider. |

For the interfaces between these modules, see [how a trial is scored](experimental_functions.md), the [evaluator API](evaluator_api.md), and the [RAG-CM entry points](rag_cm/README.md).
