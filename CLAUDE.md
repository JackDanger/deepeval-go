# deepeval-go

A faithful Golang port of [DeepEval](https://github.com/confident-ai/deepeval) — an LLM evaluation framework for testing RAG pipelines, agents, and chatbots.

## Module

```
module github.com/jackdanger/deepeval-go
```

## Package Structure

```
deepeval-go/
├── CLAUDE.md
├── go.mod
├── testcase/            # LLMTestCase, ConversationalTestCase, Turn, ToolCall
├── metrics/
│   ├── base.go          # Metric interface + BaseMetric struct
│   ├── exactmatch/      # ExactMatchMetric (no LLM required)
│   ├── patternmatch/    # PatternMatchMetric (no LLM required)
│   ├── geval/           # GEval — foundation for all LLM-based metrics
│   └── rag/             # AnswerRelevancy, Faithfulness, ContextualPrecision,
│                        # ContextualRecall, ContextualRelevancy
├── models/
│   ├── base.go          # LLM interface (mirrors DeepEvalBaseLLM)
│   └── openai/          # OpenAI implementation
├── evaluate/
│   ├── evaluate.go      # evaluate(), AssertTest()
│   └── result.go        # EvaluationResult, TestResult
├── dataset/             # EvaluationDataset, Golden
└── testutil/            # Digital twins (MockLLM, RecordingLLM) + harnesses
```

## Porting Conventions

- **Interface names** drop the `Base` prefix: `DeepEvalBaseLLM` → `LLM` interface in `models/base.go`.
- **Metric naming** follows Go conventions: `AnswerRelevancyMetric` → `AnswerRelevancy` struct in package `rag`.
- **Async** Python methods (`a_measure`) become Go goroutines; the public API is synchronous with an optional `context.Context`.
- **Structured output** from the LLM is always JSON; use `encoding/json` with schema-typed response structs.
- **No global state** — avoid Python singletons; pass config explicitly.
- **Error handling** — metrics return `(float64, error)` from `Measure`; never panic on bad LLM output, return a descriptive error instead.
- **Thresholds** — default values match the Python library exactly (documented per metric).

## Phased Plan

Each phase ends with `go test ./...` passing. Never advance until the current phase is green.

| Phase | Scope | Verification |
|-------|-------|-------------|
| 1 | `testcase`, `metrics/base`, `models/base` | `go test ./testcase/... ./metrics/... ./models/...` |
| 2 | `testutil` digital twins + harnesses | `go test ./testutil/...` |
| 3 | `metrics/exactmatch`, `metrics/patternmatch` | `go test ./metrics/exactmatch/... ./metrics/patternmatch/...` |
| 4 | `metrics/geval` with MockLLM | `go test ./metrics/geval/...` |
| 5 | `metrics/rag` (5 metrics) with MockLLM | `go test ./metrics/rag/...` |
| 6 | `evaluate` package | `go test ./evaluate/...` |
| 7 | `dataset` package | `go test ./dataset/...` |

### Phase-gate command

```bash
go test ./... -count=1 -race
```

All tests must pass with `-race`. No skips unless explicitly annotated with `t.Skip("requires real LLM: <reason>")`.

## Digital Twins

All external LLM dependencies are replaced by **digital twins** in tests. Never call real APIs in unit or integration tests.

| Twin | File | Purpose |
|------|------|---------|
| `MockLLM` | `testutil/mock_llm.go` | Scripted responses keyed by prompt substring |
| `RecordingLLM` | `testutil/recording_llm.go` | Records real calls to JSON fixtures; replays offline |
| `ErrorLLM` | `testutil/error_llm.go` | Always returns an error — tests error paths |
| `CountingLLM` | `testutil/counting_llm.go` | Wraps another LLM and counts calls — verifies caching |

Each twin has its own `_test.go` harness that verifies the twin's contract independently before it is used in metric tests.

## Adding a New Metric

### Boilerplate (copy-paste template)

```go
package mypkg

import (
    "context"
    "encoding/json"
    "fmt"

    "github.com/jackdanger/deepeval-go/metrics"
    "github.com/jackdanger/deepeval-go/models"
    "github.com/jackdanger/deepeval-go/testcase"
)

type MyMetric struct {
    metrics.BaseMetric
    Model models.LLM
}

func New(model models.LLM) *MyMetric {
    return &MyMetric{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (m *MyMetric) Name() string { return "MyMetric" }

func (m *MyMetric) RequiredParams() []testcase.Param {
    return []testcase.Param{testcase.ParamActualOutput}
}

type myResp struct {
    Score  float64 `json:"score"`  // 0-10
    Reason string  `json:"reason"`
}

func (m *MyMetric) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
    if err := metrics.ValidateParams(tc, m.RequiredParams()); err != nil {
        return metrics.Result{}, err
    }
    raw, err := m.Model.GenerateWithSchema(ctx, myPrompt(tc), models.SchemaRequest{})
    if err != nil {
        return metrics.Result{}, fmt.Errorf("my_metric: LLM call failed: %w", err)
    }
    var resp myResp
    if err := json.Unmarshal([]byte(raw), &resp); err != nil {
        return metrics.Result{}, fmt.Errorf("my_metric: invalid JSON (%w): %s", err, raw)
    }
    return m.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}
```

### Rules
1. **All LLM scores are 0-10** — divide by 10.0 to normalise to [0,1].
2. **Multi-step metrics** (like Faithfulness) make 2 LLM calls with distinct prompt substrings so `MockLLM.On()` can target each.
3. **No-LLM metrics** (ExactMatch, PatternMatch, ToolCorrectness, JsonCorrectness) use pure Go logic — no `Model` field.
4. **Conversational metrics** implement `metrics.ConversationalMetric`, not `metrics.Metric`.
5. Each metric package has exactly: `<name>.go`, `prompt.go`, `<name>_test.go`.
6. Run `make test-race` after each new package — never advance with a red gate.

## LLM Prompt Design

Every LLM call must:
1. Use a named `prompt.Template` constant in the metric's package.
2. Unmarshal the response into a typed struct (not `map[string]any`).
3. Return a structured error if unmarshalling fails, including the raw LLM output.

## Key Python → Go Mappings

| Python | Go |
|--------|----|
| `LLMTestCase` | `testcase.LLMTestCase` |
| `BaseMetric` | `metrics.Metric` interface + `metrics.BaseMetric` struct |
| `DeepEvalBaseLLM` | `models.LLM` interface |
| `evaluate(test_cases, metrics)` | `evaluate.Run(ctx, testCases, metrics)` |
| `assert_test(tc, metrics)` | `evaluate.Assert(t, ctx, tc, metrics)` |
| `EvaluationResult` | `evaluate.Result` |
| `GEval` | `geval.GEval` |

## Running Tests

```bash
# All tests
go test ./... -race

# Single package
go test ./metrics/geval/... -v -race

# Only tests that don't need a real LLM
go test ./... -race -run "^Test[^Live]"

# Live tests (requires OPENAI_API_KEY)
OPENAI_API_KEY=sk-... go test ./... -race -run "^TestLive"
```
