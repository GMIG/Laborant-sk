# Shipment Delay Domain Design

Date: 2026-06-25

Status: draft design for review

## Purpose

Create a small, plausible corporate Python codebase that demonstrates an internal AI-assisted logistics operations service.

The codebase is not the main product. It is a realistic external target project for Laborant. Laborant will later scan this repository, discover what can be evaluated, generate evaluation experiments, and create CI-ready evaluation assets.

The project should look like a small slice of a real company logistics system, not like a toy notebook.

## Repository Boundary

This project must be a separate repository in the LAB_REPOS workspace.

Local placement:

```text
C:\Users\Ivan\_dev\TURING_AIE\shipment-delay-domain
```

Repository identity:

```text
repository: shipment-delay-domain
package: shipment_delay_domain
```

The repository should be a sibling of the existing repos:

```text
LAB_REPOS/
  lab-core/
  labrat-sk/
  toy-math-domain/
  char-lab/
  shipment-delay-domain/
```

The target repository must have its own virtual environment. It must not reuse the Labrat environment.

Recommended local environment:

```text
shipment-delay-domain/.venv-shipment-delay
```

The repository must not depend on `labrat-sk`, `lab-core`, `toy-math-domain`, or any Labrat-specific package. It should be an ordinary target codebase that Laborant happens to scan later.

The first implementation should not create a Labrat manifest, `LABRAT_MODELS`, `LABRAT_FUNCTIONS`, or other discovery shortcuts. R1 should discover the package from normal Python code.

## Domain

The domain is:

```text
shipment delay triage and operational routing
```

The service receives shipment cases and uses real LLM calls to:

1. classify the likely reason for a shipment problem
2. recommend the next operational action

The service should be minimal but believable. It should not require a database, Docker, authentication, or external logistics APIs.

## Main Runners

The project should expose two main LLM-backed runner functions:

```text
classify_delay_cause(case, settings) -> DelayCauseClassification
classify_triage_action(case, delay_classification, settings) -> ShipmentTriageDecision
```

The main runners must not be mocked. They should call a real chat model through a small provider wrapper. API credentials should be configured through environment variables.

The real LLM runners are intentionally non-deterministic. This gives Laborant a target where repeated trials, evaluator choice, confidence thresholds, and CI evaluation design are meaningful.

## Models

Use Pydantic models for all inputs and outputs.

Core input model:

- `ShipmentCase`

Useful fields:

- case id
- customer tier
- origin
- destination
- carrier
- shipment mode
- promised delivery date or service level
- current status
- latest tracking event
- free-text operations notes
- missing-document flags
- damage indicator
- weather or disruption notes
- customer message

Delay-cause output:

- `DelayCauseClassification`

Allowed cause labels:

- `customs_delay`
- `carrier_issue`
- `address_problem`
- `warehouse_delay`
- `weather_disruption`
- `damaged_goods`
- `customer_change_request`
- `missing_documents`
- `unknown`

Triage output:

- `ShipmentTriageDecision`

Fields:

- `severity`: `low`, `medium`, `high`, `critical`
- `customer_impact`: `none`, `minor`, `significant`, `severe`
- `route_to`: `carrier_ops`, `customs_team`, `warehouse_ops`, `customer_support`, `insurance_claims`, `human_review`
- `recommended_action`
- `confidence`
- `requires_human_review`

Settings model:

- `LogisticsLLMSettings`

Fields:

- provider
- model name
- prompt version
- temperature
- timeout
- max tokens
- API key environment variable name

## LLM and Prompt Boundary

The package should include prompt templates for both classifiers.

Prompt rendering should be deterministic and testable. Runner functions should call the provider only after all prompt inputs have been validated and rendered.

The provider wrapper should be deliberately small:

- one request type
- one response type
- one chat-completion call path
- provider-specific environment variables
- timeout handling

The runner should request JSON output and parse the model response into Pydantic models.

Malformed model output should be handled robustly:

- invalid JSON
- valid JSON with wrong fields
- invalid enum values
- missing confidence
- confidence outside allowed range
- empty content
- provider timeout

The runner should return or raise typed errors consistently. The implementation plan should choose the exact error contract, but the design requirement is that Laborant can later identify malformed-output handling as an evaluable behavior.

## Samples

The package should include a small labelled sample set.

Each sample should include:

- `ShipmentCase`
- expected delay-cause label
- optional expected severity
- optional expected route
- rationale

The samples should be deliberately useful but incomplete. They should help Laborant discover possible evaluation assets without solving all evaluation needs in the domain package.

Sample themes:

- missing commercial invoice at customs
- carrier missed pickup scan
- invalid destination address
- warehouse backlog after cut-off
- storm disruption on a lane
- damaged goods reported by recipient
- customer asks to reroute after dispatch
- ambiguous case with weak evidence

## Evaluator Helpers

The package should include one or two simple evaluator/helper functions, but it should not include a perfect full evaluator.

Allowed helpers:

- schema compliance evaluator
- severity rule evaluator
- human-review threshold evaluator

Examples:

- high or critical severity should require human review
- confidence below a configured threshold should require human review
- damaged goods should normally route to insurance claims or human review
- missing documents should normally route to customs team or human review

Do not include a full label-correctness evaluator for every possible label. Expected labels in samples should exist so Laborant can later discover the need for generated script-local evaluators or external evaluation assets.

## Tests

The repository should include many pytest tests, focused on deterministic surfaces.

Required deterministic tests:

- Pydantic schema validation
- prompt rendering
- JSON parsing
- malformed model output handling
- evaluator/helper functions
- routing and severity business rules
- settings loading
- sample-data validity

Optional integration tests:

- real LLM calls

Integration tests must be skipped unless credentials are available.

Do not make the whole project deterministic. The real LLM-backed runners should remain non-deterministic because they call an actual model.

## Demo Flow for Laborant

Laborant should later scan selected paths such as:

- model/schema files
- LLM provider wrapper
- delay-cause runner
- triage-action runner
- prompt templates
- parser and validation helpers
- sample-data file
- tests or examples if present

The ingestion agent should later identify:

- `ShipmentCase`
- `DelayCauseClassification`
- `ShipmentTriageDecision`
- `LogisticsLLMSettings`
- `classify_delay_cause`
- `classify_triage_action`
- allowed delay-cause labels
- allowed severity, impact, and route values
- prompt versions
- sample cases with expected labels
- helper evaluators
- real LLM provider requirements

Generated case examples for this target:

- missing commercial invoice at customs -> `missing_documents` or `customs_delay`
- carrier missed pickup scan -> `carrier_issue`
- invalid destination address -> `address_problem`
- warehouse backlog after order cut-off -> `warehouse_delay`
- storm disruption on the delivery lane -> `weather_disruption`
- recipient reports crushed package -> `damaged_goods`
- customer requests reroute after dispatch -> `customer_change_request`
- vague status note with weak evidence -> `unknown`

The first runnable experiment can compare conditions such as:

- clear vs ambiguous shipment cases
- delay-cause classification vs triage-action classification
- confidence threshold behavior
- prompt version behavior
- wording variants of the same operational scenario
- human-review threshold behavior

The first report should avoid claiming production model quality. It should describe whether the selected runner behaved consistently on the generated cases, whether schema and business-rule checks passed, and where evaluator uncertainty remains.

## Non-Goals

R0 should not include:

- database storage
- Docker
- web authentication
- external logistics APIs
- dependency on Labrat internals
- Labrat-specific manifest exports
- a full FastAPI service unless it stays very thin
- a perfect evaluator suite
- synthetic complexity for its own sake

## Acceptance Criteria

R0 is ready for implementation planning when this spec answers:

- where the repository lives in LAB_REPOS
- which virtual environment belongs to the repository
- which package and module names to use
- which models, runners, prompts, samples, and helper evaluators belong in scope
- which tests are deterministic
- which tests are skipped integration tests
- which surfaces must remain discoverable by Laborant without explicit Labrat registries
