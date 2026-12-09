# Screenshots

### Automated Test Suite Summary (`pytest -q`)

![Automated test suite output: 9 pytest checks passing across dataset formatting, LLM-as-a-Judge filtering, QLoRA spec generation, SQLite holdout evaluation, quantization manifests, and OpenAI-compatible serving](01_tests.png)

### FastAPI Endpoint Execution: `POST /v1/chat/completions` (Text-to-SQL Completion)

![Swagger UI execution of POST /v1/chat/completions returning SQL JOIN query, token usage, and vllm_metrics](03_api_call1_post-v1-chat-completions.png)

### FastAPI Endpoint Execution: `GET /v1/models` (OpenAI-Compatible Model Registry)

![Swagger UI execution of GET /v1/models listing llama-3.1-8b-enterprise-sql-awq model metadata](03_api_call2_get-v1-models.png)

### FastAPI Interactive OpenAPI 3.1 Documentation (`/docs`)

![FastAPI Swagger UI displaying vLLM High-Throughput OpenAI-Compatible Serving Gateway v1.0.0 endpoints and schemas](03_api_docs.png)

### CLI Help & Available Options (`--help`)

![CLI help output listing --run-pipeline and --artifacts-dir options](04_cli_1.png)
