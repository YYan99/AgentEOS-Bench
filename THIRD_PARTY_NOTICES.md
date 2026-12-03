# Third-party notices

## LLM4AD

AgentEOS-Bench includes code from LLM4AD, copyright Optima Group. It includes adapters for code generation and sampling, portions of the FunSearch and ReEvo workflows, and the legacy evaluator classes. See [NOTICE](NOTICE) for the affected paths and [ReEvo provenance](eos/algorithms/reevo/upstream.json) for the upstream revision.

We include the [BSD-2-Clause license text](eos/LLM4AD_LICENSE.txt). See the upstream [LICENSE](https://github.com/Optima-CityU/LLM4AD/blob/main/LICENSE), [NOTICE](https://github.com/Optima-CityU/LLM4AD/blob/main/NOTICE), and [third-party notices](https://github.com/Optima-CityU/LLM4AD/blob/main/THIRD_PARTY_NOTICES.md). The upstream notices clarify that academic citation and contacting the LLM4AD team for commercial collaboration are voluntary, not license conditions.

## DeepMind FunSearch program database

The bundled [program database](eos/algorithms/funsearch/programs_database.py), copyright 2023 DeepMind Technologies Limited, retains [Apache-2.0](eos/algorithms/funsearch/LICENSE). Its header preserves the original notices and records the changes for AgentEOS-Bench.

## Optional DSH workspace plugin

The [plugin](sandbox/eos_dsh/plugin/) references `@deepseek-ai/dsh-tools` and `@deepseek-ai/dsh-skill-filesystem`. These packages are not bundled and are subject to their own upstream terms.
