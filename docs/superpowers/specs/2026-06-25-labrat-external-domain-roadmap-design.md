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

Support-ticket classification is the preferred demo field.

It is useful because the input and output contracts are easy to understand:

- ticket text
- category
- priority
- confidence
- routing or assignment decision

It also naturally supports stochastic-evaluation concepts:

- repeated samples
- generated candidate tickets
- category correctness
- priority correctness
- confidence thresholds
- low-confidence handling
- evaluator ambiguity

The first external sample target should be a small support-ticket classifier, not a large production system.

Recommended target sequence:

1. Use `kajoban/SupportTicketClassifier` as the first engineering fixture because it is small, FastAPI-based, uses Pydantic models, has a prediction runner, and includes data generation and training scripts.
2. Use `mohd-musheer/Support-Ticket-Classifier` as a demo-narrative reference because category plus priority makes the evaluation story clearer.
3. Use `MoeAG/ticket-assignment-classifier` later as a stress target because it adds active learning, external support API integration, side effects, confidence thresholds, and richer routing behavior.

External repositories should be cloned and used as local targets. Labrat should not vendor their code into this repository for the MVP.

## Roadmap Shape

The next roadmap is split into five releases.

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

For support tickets, a generated case could contain:

- ticket text
- expected category if known or inferred
- expected priority if known or inferred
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

## Support-Ticket Demo Flow

The support-ticket demo should show the full promise with a small target.

Example selected paths:

- model/schema file
- API or prediction file
- training file
- sample-data generation file
- tests or examples if present

The ingestion agent should identify:

- ticket input model
- prediction output model
- prediction runner
- category labels
- priority mapping when present
- training or sample-data source
- side effects such as database writes or external API calls

Generated case examples:

- "I cannot log into my account" -> login issue
- "I was charged twice this month" -> billing
- "The app crashes on startup" -> bug report
- "Can you add dark mode?" -> feature request

The first runnable experiment can compare conditions such as:

- easy vs ambiguous tickets
- category-only vs category-plus-priority
- confidence threshold behavior
- generated sample wording variants

The first report should avoid claiming production model quality. It should describe whether the selected runner behaved consistently on the generated cases and where evaluator uncertainty remains.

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

Side effects should be annotated and surfaced. For example, a support-ticket runner that writes to MongoDB is still a valid target, but the user should know that probing it may require MongoDB and may create records.

## Testing Strategy

The implementation should be developed against fixtures, not only live GitHub clones.

Test fixture categories:

- tiny pure support-ticket classifier
- support-ticket classifier with Pydantic models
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
- whether the support-ticket demo target should prioritize engineering cleanliness or public demo appeal
- how much UI review is needed before a proposed annotation becomes runnable

## Acceptance Criteria

This roadmap is ready for implementation planning when the reviewed design answers these questions clearly:

- How does a user select a target repository and paths?
- What does the ingestion agent read?
- What does it output before user review?
- What cannot become runnable without approval?
- How are generated cases represented?
- What exactly happens during one-function probing?
- How does Labrat handle absent evaluators?
- What is saved in latest-state persistence?
- What Braintrust artifact is exported?
- Which support-ticket sample is used first?

## First Implementation Slice

The first implementation slice should be R1 plus the smallest useful part of R2:

- introduce `load_domain_runtime()`
- support selected Python paths
- produce raw manifest candidates without requiring target registries
- add minimal LLM-proposed annotations with provenance and uncertainty
- support human approval of runnable annotations
- generate a few candidate support-ticket cases
- probe one selected runner with one generated case

This slice should stop before Braintrust, persistence, and expanded statistics unless those pieces are needed to prove the ingestion boundary.
