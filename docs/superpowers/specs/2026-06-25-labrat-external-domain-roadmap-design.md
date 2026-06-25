# Labrat External Domain Roadmap Design

Date: 2026-06-25

Status: draft design for review

## Purpose

Labrat should move from a hardwired toy math demonstration toward a practical developer tool that can read a selected Python codebase, understand the available stochastic or model-backed functions, generate a runnable evaluation workflow, and export useful evaluation artifacts.

The product promise is:

> Laborant helps AI and software teams move from "we think it works" to structured evidence. It understands the codebase, identifies what can be tested, designs evaluations and experiments, generates runnable test scripts, and produces traceable reports.

This design keeps that promise narrow enough for the next implementation cycle. It does not try to make Labrat a general code-indexing platform, a secure remote executor, a full statistics suite, or a complete external eval-system replacement.

## Current State

Labrat currently loads a fixed `toy_math_domain` runtime through `load_toy_math_domain_runtime()`.

The current runtime depends on explicit package-level registries:

- `LABRAT_MODELS`
- `LABRAT_FUNCTIONS`
- `LABRAT_DOMAIN_DESCRIPTION`

The raw manifest is built from those registries with Python inspection. Human-written annotation overlays then describe variables, runner functions, evaluator functions, and control parameters.

The Planner can already:

- read a domain manifest
- resolve an experiment design
- run a runner probe
- run an evaluator probe
- write a generated experiment script
- check the generated script
- execute the script through the controlled script runner
- generate a report

Script-local evaluator generation already exists in the design flow. The next work should refine its protocol, not treat it as a new concept.

## Target User

The first target user is a developer who owns or can run the target codebase locally.

They have a Python project containing one or more functions whose outputs are stochastic, model-backed, or otherwise worth evaluating over repeated samples. They want Labrat to help them discover a runnable evaluation surface without manually writing a manifest from scratch.

## Chosen Demo Field

The first target domain should be a self-built corporate logistics codebase:

```text
shipment delay triage and operational routing
```

This becomes R0: a small but believable Python project that Labrat can later scan, understand, and evaluate.

The target codebase is not the main product. It is a realistic local target for Labrat. It should look like a small slice of an internal logistics operations service, not a toy notebook and not a production platform.

The domain is useful because the input and output contracts are easy to understand while still leaving meaningful evaluation ambiguity:

- shipment case text and structured metadata
- delay-cause classification
- severity and customer-impact triage
- routing to an operations team
- recommended action
- confidence
- human-review decision

It naturally supports stochastic-evaluation concepts:

- repeated trials against a real LLM runner
- generated case variants
- confidence thresholds
- schema compliance
- partial business-rule evaluation
- evaluator gaps
- CI-ready eval assets

Support-ticket classification remains a useful reference pattern for later external-repo demos, but it is no longer the first target. R0 should be owned by us so the codebase can be small, installable, realistic, and tuned to expose the exact behaviors Labrat needs to discover.

## Roadmap Shape

The next roadmap is split into six releases.

### R0: Self-Built Logistics Target Codebase

R0 creates the first realistic target project for Labrat.

The project should be a small, installable Python package that demonstrates an internal AI-assisted logistics operations service. It should be developed as a separate target codebase, not as part of `labrat_sk` internals.

Recommended package identity:

```text
repository: shipment-delay-domain
package: shipment_delay_domain
```

The package should be minimal but plausible. It should not require a database, Docker, authentication, or external logistics APIs.

The domain is shipment delay triage and operational routing.

The package receives shipment cases and uses real LLM calls to:

1. classify the likely reason for a shipment problem
2. recommend the next operational action

The main LLM-backed runners are:

```text
classify_delay_cause(case, settings) -> DelayCauseClassification
classify_triage_action(case, delay_classification, settings) -> ShipmentTriageDecision
```

The main runners must not be mocked. They should call a real chat model through a small provider wrapper. API credentials should be read from environment variables.

#### R0 Models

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

#### R0 LLM and Prompt Boundary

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

The runner should return or raise typed errors consistently. The implementation plan should choose the exact error contract, but the design requirement is that Labrat can later identify malformed-output handling as an evaluable behavior.

#### R0 Samples

The package should include a small labelled sample set.

Each sample should include:

- `ShipmentCase`
- expected delay-cause label
- optional expected severity
- optional expected route
- rationale

The samples should be deliberately useful but incomplete. They should help Labrat discover possible eval assets without solving all evaluation needs in the domain package.

Sample themes:

- missing commercial invoice at customs
- carrier missed pickup scan
- invalid destination address
- warehouse backlog after cut-off
- storm disruption on a lane
- damaged goods reported by recipient
- customer asks to reroute after dispatch
- ambiguous case with weak evidence

#### R0 Evaluator Helpers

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

Do not include a full label-correctness evaluator for every possible label. Expected labels in samples should exist so Labrat can later discover the need for generated script-local evaluators or external eval assets.

#### R0 Tests

R0 should include many pytest tests, focused on deterministic surfaces.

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

The project should not pretend to be deterministic. The real LLM-backed runners are intentionally non-deterministic because they call an actual chat model. This is the point: Labrat needs a target where repeated trials, evaluator choice, confidence thresholds, and CI evaluation design are meaningful.

#### R0 Non-Goals

R0 should not include:

- database storage
- Docker
- web authentication
- external logistics APIs
- a full FastAPI service unless it stays very thin
- a perfect evaluator suite
- synthetic complexity for its own sake

The project should be realistic enough for Labrat ingestion and small enough to understand quickly.

### R1: Path-Scoped Python Code Ingestion

R1 replaces the hardwired toy-domain runtime loader with a generic domain-runtime loading path.

The new loader should be named:

```text
load_domain_runtime()
```

It should not expect the target package to define `LABRAT_MODELS` or `LABRAT_FUNCTIONS`.

Inputs:

- repository root
- selected Python files or directories
- initial domain description from the user

Scope:

- Python only
- selected files and selected subpaths define the extraction surface
- whole-repo search is available as context for understanding dependencies
- ingestion does not execute target functions
- ingestion does not modify target code

The selected paths determine which functions and models are candidates for the manifest. Whole-repo search is used to understand related model constructors, tests, examples, imports, and call sites.

The ingestion agent is an LLM coding agent that reads code, understands it, and proposes annotations. It does not code. It does not call target functions. It produces reviewable manifest and annotation proposals.

R1 should preserve the current raw manifest shape where possible:

- models
- fields
- functions
- function parameters
- return types

R1 may add minimal metadata fields where needed for review and uncertainty:

- source path
- qualified name
- provenance
- confidence
- uncertainty or review note

Anything inferred but not verifiable should be marked as uncertain and require user approval before it becomes part of the runnable manifest.

### R2: Generated Case Layer and Probe Protocol

R2 introduces a minimal generated-case layer.

Inputs:

- reviewed manifest
- initial domain description
- selected runner candidate
- codebase examples from tests or sample data where available

Output:

- a small set of candidate call cases

For shipment triage, a generated case could contain:

- structured shipment case fields
- operations notes
- customer message
- expected delay-cause label if known or inferred
- expected severity if known or inferred
- expected route if known or inferred
- expected human-review decision if known or inferred
- rationale
- source of the expectation
- uncertainty marker

These cases are not the final experiment dataset. They are the first bridge between code ingestion and runnable probes.

The probe boundary stays narrow:

- probe one function at a time
- allow multiple runner functions
- allow multiple probes per runner
- generate arguments from code, tests, examples, and the user description
- record side effects or environmental requirements when observed

Evaluator handling:

- use existing evaluator functions when present
- if no evaluator exists, allow the Planner to write evaluator logic inside the generated experiment script
- mark script-local evaluator generation as an existing capability that needs a clearer protocol

The main R2 improvement is not "make evaluators exist." The improvement is to make generated evaluator logic explicit, reviewable, and traceable.

### R3: Minimal Persistence

R3 adds latest-state persistence.

Convention:

- save only the latest state by default
- start a fresh state for a new session
- save explicitly through a button or action
- do not build full historical run storage in the MVP

Persisted state should include:

- session id
- selected repository root
- selected paths
- initial domain description
- raw manifest
- annotation overlay
- reviewed domain manifest
- generated case candidates
- latest experiment design
- latest generated script
- latest checker result
- latest probe results
- latest execution result
- latest report
- chat messages
- visible tool events

Persistence should be local and file-based for the MVP.

The state file should be treated as Labrat-owned output, not as part of the target domain codebase.

### R4: Braintrust Adapter

R4 adds a minimal Braintrust export path.

Labrat remains the local runner. Braintrust is not expected to call the user's repository code remotely.

The boundary is:

- Labrat designs and runs experiments locally
- Labrat exports datasets, experiment records, scores, and metadata in a Braintrust-friendly form
- CI can run the Labrat-generated script or Braintrust eval wrapper locally
- Braintrust stores and compares evaluation results

R4 should prefer Braintrust first, not Langfuse or Google eval infrastructure.

Minimal Braintrust artifacts:

- dataset items generated from Labrat cases or reviewed examples
- task function wrapper around the selected runner
- scorer function wrapper around existing or script-local evaluator logic
- experiment metadata with manifest id, selected paths, git revision, and Labrat session id

The adapter should not block the core local workflow. If Braintrust credentials or package dependencies are missing, Labrat should still generate and run local experiments.

### R5: Statistics Improvements

R5 adds small, high-value statistics rather than a broad statistical platform.

Initial additions:

- boolean rate with confidence interval
- numeric mean with confidence interval
- paired boolean difference when two conditions share the same cases
- simple bootstrap interval where appropriate
- count summaries for failures, timeouts, invalid outputs, and evaluator errors

Reports should include uncertainty language when sample sizes are small.

Deferred statistics:

- clustered standard errors
- power analysis
- multiple-comparison correction
- token-probability statistics
- full experiment-design optimizer

## Manifest Direction

The raw manifest should remain JSON-like and reviewable.

Python ASTs should not become the manifest format.

Inspection remains useful because it gives live Python signatures, type hints, and Pydantic fields. Static reading remains useful because it can inspect selected files, tests, examples, and call sites without executing domain functions.

The MVP should combine both:

- static code reading for discovery and annotation proposals
- Python import and inspection for reviewed, runnable objects

The design should not require target packages to expose package-level registries.

## Data Flow

The intended flow is:

```text
user selects repository root and paths
|
v
user provides initial domain description
|
v
LLM ingestion agent reads selected paths and whole-repo context
|
v
raw manifest candidates are created
|
v
annotation candidates are created with provenance and uncertainty
|
v
user reviews and approves the runnable manifest
|
v
case generator creates candidate call cases
|
v
Planner probes one selected runner at a time
|
v
Planner resolves experiment design
|
v
Planner writes checked experiment script
|
v
script runner executes locally
|
v
Labrat reports observations, statistics, limitations, and next steps
|
v
optional Braintrust export
```

## R0 Logistics Demo Flow

The shipment-delay domain should show the full promise with a self-built, realistic target.

Example selected paths:

- model/schema files
- LLM provider wrapper
- delay-cause runner
- triage-action runner
- prompt templates
- parser and validation helpers
- sample-data file
- tests or examples if present

The ingestion agent should identify:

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

Generated case examples:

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

## Error Handling and Safety

Ingestion errors:

- unreadable path
- unsupported file type
- import failure
- no candidate runner
- ambiguous runner candidates
- missing model artifact
- missing dependency

Probe errors:

- missing required argument
- invalid generated argument
- function raises
- model file not found
- service unavailable
- external dependency unavailable
- side effect detected

Script errors:

- checker rejection
- timeout
- invalid result structure
- evaluator adaptation failure
- no scalar observation

The UI should report these as workflow facts, not hide them. A failed probe is useful evidence about what the target code requires.

Side effects should be annotated and surfaced. For R0, the expected side effect is a paid or metered external LLM call. The target project should not write to a database or call logistics APIs.

## Testing Strategy

The implementation should be developed against fixtures, not only live GitHub clones.

Test fixture categories:

- tiny logistics classifier with Pydantic models
- runner using a real provider wrapper
- runner with malformed JSON handling
- runner with missing model artifact
- runner with side effect marker
- evaluator absent, requiring script-local evaluator generation
- multiple runner candidates
- selected file in `services/` using model in `models/`
- examples available in tests

Key tests:

- selected paths limit extracted candidate functions
- whole-repo context can discover related models and examples
- ingestion does not call target functions
- uncertain annotations stay non-runnable until reviewed
- generated cases can feed probe arguments
- one-function probe records success and failure correctly
- script-local evaluator declaration remains compatible with checker rules
- persisted latest state round-trips
- Braintrust export can be generated without running Braintrust remotely

## Non-Goals

The next implementation cycle should not attempt:

- general multi-language ingestion
- AST-as-manifest storage
- automatic code modification in target repositories
- remote execution inside Braintrust, Langfuse, or Google infrastructure
- full historical run database
- production sandboxing for hostile code
- complete statistical inference platform
- automatic discovery of every callable in a repository

## Open Decisions for Later

The following should be refined after this draft is reviewed:

- exact manifest field additions for provenance, uncertainty, source path, and review status
- whether typical passing examples live in the manifest or a later call-recipe layer
- exact generated-case schema
- exact persistence file path and naming
- exact Braintrust export shape
- exact R0 repository name if `shipment-delay-domain` is not accepted
- exact provider support for the first real LLM wrapper
- whether R0 should include a thin API layer or stay package-only
- how much UI review is needed before a proposed annotation becomes runnable

## Acceptance Criteria

This roadmap is ready for implementation planning when the reviewed design answers these questions clearly:

- What separate target package will R0 create?
- Which Pydantic models, runners, prompt templates, samples, and tests belong in R0?
- Which R0 functions must call a real LLM and which tests must stay deterministic?
- How does a user select a target repository and paths?
- What does the ingestion agent read?
- What does it output before user review?
- What cannot become runnable without approval?
- How are generated cases represented?
- What exactly happens during one-function probing?
- How does Labrat handle absent evaluators?
- What is saved in latest-state persistence?
- What Braintrust artifact is exported?

## First Implementation Slice

The first implementation slice should be R0 only:

- create the separate `shipment-delay-domain` package
- define Pydantic input, output, and settings models
- add prompt templates for both classifiers
- add a small provider wrapper for real chat-model calls
- implement `classify_delay_cause`
- implement `classify_triage_action`
- add JSON parsing and malformed-output handling
- add a labelled sample shipment-case set
- add simple evaluator/helper functions
- add deterministic pytest coverage
- add skipped integration tests for real LLM calls

The second implementation slice should be R1 plus the smallest useful part of R2:

- introduce `load_domain_runtime()`
- support selected Python paths
- produce raw manifest candidates without requiring target registries
- add minimal LLM-proposed annotations with provenance and uncertainty
- support human approval of runnable annotations
- generate a few candidate shipment cases
- probe one selected runner with one generated case

The R1/R2 slice should stop before Braintrust, persistence, and expanded statistics unless those pieces are needed to prove the ingestion boundary.
