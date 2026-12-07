# Live integration preflight (no calls executed)

The provider uses Azure's deployment-path chat completions API for `endpoint_type: azure_openai`. Set the resource endpoint (scheme and host only), deployment name, supported API version, and `AZURE_OPENAI_API_KEY` in the process environment. The code sends `api-key`, messages, temperature, and `max_completion_tokens`; it reads only `choices[0].message.content` as the final answer, while keeping `reasoning_content` separate. `length` and `content_filter` responses fail the sample and remain visible in coverage. Azure's current documentation shows the [deployment-path endpoint and key header](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/fine-tuning-deploy) and [completion limit and finish reasons](https://learn.microsoft.com/azure/ai-services/openai/how-to/chatgpt). The selected deployment may require a fixed temperature, which can be set with `fixed_temperature` in its YAML entry. Check that deployment's model-specific restrictions before calling it.

The older `endpoint_type: azure_ai` route uses `/models/chat/completions` and `max_tokens`, as specified by the [Azure AI Model Inference REST reference](https://learn.microsoft.com/en-us/rest/api/microsoftfoundry/model-inference/get-chat-completions/get-chat-completions?view=rest-microsoftfoundry-model-inference-2024-05-01-preview). Microsoft labels that route deprecated. Both request shapes have mocked tests, but neither has been tested against a real endpoint here. The provider retries transport failures and HTTP 408, 429, and 5xx; HTTP 400/401/403 errors fail immediately. Retry delays honor `retry-after-ms` and `Retry-After` (seconds or HTTP date), capped at 120 seconds, and otherwise back off exponentially.

Set `AZURE_OPENAI_API_KEY` only in the local process environment or a trusted secret manager. Do not copy any credential from the historical archive. `base_url`, `deployment_name`, `api_version`, `endpoint_type`, `tpm`, and `rpm` must match the actual provisioned deployment. The example quotas in `pilot/azure_*_template.yaml` are placeholders, not discovered limits. Keep the two templates identical except for `run_name` and `history_mode`. `seeds` govern simulator behavior; Azure does not receive a sampling seed.

After the owner approves live charges, start with a **single five-turn scenario** using a temporary copy of one Azure template with `scenario_ids: [pilot_social_contact_candidate_positive]` (five requests). This is a transport and persistence smoke, not a research result:

```powershell
$env:AZURE_OPENAI_API_KEY = '<set securely outside project files>'
psyche-eval plan --config pilot/azure_smoke_local.yaml
psyche-eval run --dry-run --config pilot/azure_smoke_local.yaml
psyche-eval run --config pilot/azure_smoke_local.yaml
psyche-eval verify --run-id <printed_run_id>
psyche-eval annotation-template --run-id <printed_run_id> --output pilot/smoke_pending.json
```

`azure-check` also makes a paid chat request. Do not use it as a no-cost validation. Verify the target model's output cap, system-message support, JSON-mode support if a judge is enabled, safety settings, and deployment quotas. A live judge is a separate deployment and extra request budget; this pilot's primary endpoint uses human review instead. Run the full pilot only after the smoke passes and the candidate scenarios are reviewed.
