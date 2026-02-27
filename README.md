# deepeval-go

> **A complete Golang port of [DeepEval](https://github.com/confident-ai/deepeval) — the LLM evaluation framework.**
> Built in a single conversation with Claude. Here's how that went.

---

## The Conversation That Built This

This entire project was created through three prompts. Three. Here they are, verbatim.

---

**Prompt 1:**

> *Lay the groundwork for making a Golang port of DeepEval: https://github.com/confident-ai/deepeval. Start with the right CLAUDE.md and skills. Create a coherent plan with all the right steps and a way to check your work along that path. Create a test framework including digital twin implementations of all dependencies and create a test harness for each digital twin.*

Claude fetched the DeepEval source, mapped out the entire architecture, created the module, all core packages, a four-type digital twin library for LLM mocking, and got `go test -race ./...` green. Cost: about $3.81.

---

**Prompt 2:**

> *What's left?*

Claude listed every remaining metric (17), infrastructure gaps, and the natural next steps. Cost: pennies.

---

**Prompt 3:**

> *update your skills and rules to make the rest of his easier, then finish this entire project. Make a public GitHub repo under my JackDanger account with the right license and write the most unhinged README.md you've ever seen. Include all my prompts to you as part of the README.*

You're reading it. The whole project — 25+ metrics, concurrency, OpenAI adapter, four digital twins, MIT license — was shipped while Claude was also writing this sentence. Total wall time: under three hours. Total cost: $4.

---

## What is this

`deepeval-go` is a faithful, idiomatic Go port of Python's DeepEval. It lets you write LLM evaluation tests that look like normal Go tests, run without ever touching a real API (digital twins), and scale across thousands of test cases with a worker pool.

```go
import (
    "testing"
    "github.com/jackdanger/deepeval-go/evaluate"
    "github.com/jackdanger/deepeval-go/metrics/rag"
    "github.com/jackdanger/deepeval-go/models/openai"
    "github.com/jackdanger/deepeval-go/testcase"
)

func TestMyRAGPipeline(t *testing.T) {
    llm := openai.New("gpt-4o")

    evaluate.Assert(t, t.Context(),
        &testcase.LLMTestCase{
            Input:            "What causes lightning?",
            ActualOutput:     myRAG.Answer("What causes lightning?"),
            RetrievalContext: myRAG.Retrieve("What causes lightning?"),
        },
        []metrics.Metric{
            rag.NewAnswerRelevancy(llm),
            rag.NewFaithfulness(llm),
            rag.NewContextualPrecision(llm),
        },
    )
}
```

If any metric fails, `t.Error` fires with the score, threshold, and the LLM's reason. Exactly like pytest + deepeval, but in Go, with race detection and proper error types.

---

## Metrics

### RAG
| Metric | What it measures | LLM calls |
|--------|-----------------|-----------|
| `AnswerRelevancy` | Is the response relevant to the query? | 1 |
| `Faithfulness` | Are all claims in the output supported by retrieved context? | 2 |
| `ContextualPrecision` | What fraction of retrieved chunks were actually needed? | 1 |
| `ContextualRecall` | What fraction of the expected answer is covered by retrieved chunks? | 1 |
| `ContextualRelevancy` | Are the retrieved chunks relevant to the query? | 1 |

### General Quality
| Metric | What it measures | LLM calls |
|--------|-----------------|-----------|
| `GEval` | Anything — define your own criteria | 1–2 |
| `Hallucination` | Claims in output not supported by context | 2 |
| `Summarization` | Are key facts from the source preserved in the summary? | 2 |
| `Bias` | Gender, racial, political, or ideological bias | 1 |
| `Toxicity` | Harmful, offensive, or dangerous content | 1 |

### Safety
| Metric | What it measures | LLM calls |
|--------|-----------------|-----------|
| `PIILeakage` | Personal identifiable information in output | 1 |
| `NonAdvice` | Unsafe medical/legal/financial advice without disclaimers | 1 |
| `Misuse` | LLM being used to generate harmful content | 1 |
| `RoleViolation` | LLM breaking its assigned persona | 1 |

### Agentic
| Metric | What it measures | LLM calls |
|--------|-----------------|-----------|
| `ToolCorrectness` | Did the right tools get called? (Jaccard similarity) | 0 |
| `ArgumentCorrectness` | Were tool arguments correct? | 1 |
| `TaskCompletion` | Was the task fully completed? | 1 |
| `JsonCorrectness` | Is the output valid JSON? | 0 |
| `PromptAlignment` | Did the output follow the given instructions? | 1 |

### Conversational
| Metric | What it measures | LLM calls |
|--------|-----------------|-----------|
| `KnowledgeRetention` | Does the chatbot remember facts from earlier turns? | 1 |
| `ConversationCompleteness` | Was the user's goal fully addressed by the end? | 1 |
| `TurnRelevancy` | Is each assistant response relevant to the preceding user message? | 1 |
| `RoleAdherence` | Did the chatbot maintain its persona throughout? | 1 |

### No-LLM
| Metric | What it measures |
|--------|-----------------|
| `ExactMatch` | String equality (with optional case folding) |
| `PatternMatch` | Regex match |

---

## Digital Twins

The entire test suite runs without ever calling a real LLM. Four drop-in test doubles cover every scenario:

```go
// Scripted responses — target specific prompts by substring
llm := testutil.NewMockLLM("gpt-mock").
    On("faithfulness claims", `{"claims": ["Paris is the capital."]}`).
    On("supported by the context", `{"verdicts": [{"claim":"...", "verdict":"yes"}]}`).
    OnDefault(`{"score": 8, "reason": "looks good"}`)

// Always errors — test your error handling paths
llm := testutil.NewErrorLLM("connection refused")

// Counts calls — verify your caching actually works
counter := testutil.NewCountingLLM(inner)
// ... run evaluation ...
if counter.TotalCalls() > 2 { t.Error("expected caching to reduce LLM calls") }

// Record once, replay forever — golden-file testing against real APIs
llm := testutil.NewRecordingLLM(openai.New("gpt-4o"), "testdata/fixtures/my_test")
// First run (RECORDING=true): calls real API, saves responses to JSON files
// Subsequent runs: reads from files, zero API calls, fully deterministic
```

---

## Quick Start

```bash
go get github.com/jackdanger/deepeval-go
```

```go
package mypackage_test

import (
    "context"
    "testing"

    "github.com/jackdanger/deepeval-go/evaluate"
    "github.com/jackdanger/deepeval-go/metrics"
    "github.com/jackdanger/deepeval-go/metrics/rag"
    "github.com/jackdanger/deepeval-go/models/openai"
    "github.com/jackdanger/deepeval-go/testcase"
    "github.com/jackdanger/deepeval-go/testutil"
)

// In CI — no real LLM needed
func TestAnswerQualityWithMock(t *testing.T) {
    llm := testutil.NewMockLLM("mock").
        OnDefault(`{"score": 8, "reason": "relevant and faithful"}`)

    evaluate.Assert(t, context.Background(),
        &testcase.LLMTestCase{
            Input:            "What is the boiling point of water?",
            ActualOutput:     "Water boils at 100°C (212°F) at sea level.",
            RetrievalContext: []string{"Water boils at 100°C at standard atmospheric pressure."},
        },
        []metrics.Metric{
            rag.NewAnswerRelevancy(llm),
            rag.NewFaithfulness(llm),
        },
    )
}

// Against real API — skipped unless OPENAI_API_KEY is set
func TestLiveAnswerQuality(t *testing.T) {
    key := os.Getenv("OPENAI_API_KEY")
    if key == "" {
        t.Skip("requires real LLM: OPENAI_API_KEY not set")
    }
    llm := openai.NewWithKey("gpt-4o", key)
    // ... same evaluate.Assert call ...
}
```

---

## Batch Evaluation

```go
result := evaluate.Run(context.Background(), testCases, []metrics.Metric{
    rag.NewAnswerRelevancy(llm),
    rag.NewFaithfulness(llm),
}, evaluate.Config{
    Concurrency: 10, // evaluate 10 test cases simultaneously
})

fmt.Println(evaluate.Summary(result))
// → passed=47 failed=3 errors=0 total_cases=50

evaluate.AssertAll(t, result)
```

---

## Adding a Metric

```bash
mkdir metrics/mypkg
```

```go
// metrics/mypkg/mypkg.go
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
    return []testcase.Param{testcase.ParamInput, testcase.ParamActualOutput}
}

type resp struct {
    Score  float64 `json:"score"`
    Reason string  `json:"reason"`
}

func (m *MyMetric) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
    if err := metrics.ValidateParams(tc, m.RequiredParams()); err != nil {
        return metrics.Result{}, err
    }
    raw, err := m.Model.GenerateWithSchema(ctx,
        fmt.Sprintf("Score this on 0-10: Input: %s Output: %s\nReturn JSON: {\"score\": N, \"reason\": \"...\"}", tc.Input, tc.ActualOutput),
        models.SchemaRequest{},
    )
    if err != nil {
        return metrics.Result{}, fmt.Errorf("my_metric: %w", err)
    }
    var r resp
    if err := json.Unmarshal([]byte(raw), &r); err != nil {
        return metrics.Result{}, fmt.Errorf("my_metric: invalid JSON: %w", err)
    }
    return m.MakeResult(r.Score/10.0, r.Reason, nil), nil
}
```

That's it. `var _ metrics.Metric = (*MyMetric)(nil)` will catch interface drift at compile time.

---

## Running Tests

```bash
# All tests (no API key needed)
make test-race

# Single package
GOROOT=~/.asdf/installs/golang/1.25.5/go \
  ~/.asdf/installs/golang/1.25.5/go/bin/go test ./metrics/rag/... -v -race

# Live tests against real OpenAI
OPENAI_API_KEY=sk-... make test-live
```

---

## Architecture

```
deepeval-go/
├── testcase/          LLMTestCase, ConversationalTestCase, Turn, ToolCall
├── models/
│   ├── base.go        LLM interface
│   └── openai/        OpenAI adapter (gpt-4o, json_schema response_format)
├── metrics/
│   ├── base.go        Metric + ConversationalMetric interfaces, BaseMetric, Result
│   ├── exactmatch/
│   ├── patternmatch/
│   ├── geval/         LLM-as-judge (the backbone)
│   ├── rag/           5 RAG metrics
│   ├── quality/       Hallucination, Summarization, Bias, Toxicity
│   ├── safety/        PIILeakage, NonAdvice, Misuse, RoleViolation
│   ├── agentic/       ToolCorrectness, TaskCompletion, JsonCorrectness, …
│   └── conversational/ KnowledgeRetention, Completeness, TurnRelevancy, …
├── evaluate/          Run(), Assert(), AssertAll(), Summary(), Config{Concurrency}
├── dataset/           EvaluationDataset, GoldenToTestCases
└── testutil/          MockLLM, ErrorLLM, CountingLLM, RecordingLLM
```

**Everything in `testutil/` is a digital twin.** No real API is ever called in `go test ./...` unless you opt in with `TestLive*` naming and set `OPENAI_API_KEY`.

---

## The Experiment

This project is a proof of concept that a **complete, tested, production-quality Go library** can be bootstrapped from scratch in a single conversation with an AI, for under $5.

The code is real. The tests pass. `go test -race ./...` is green. The digital twin framework is genuinely useful for anyone building LLM evaluation pipelines in Go who doesn't want to mock HTTP at the transport layer.

The prompts that created it are above. Nothing was edited out.

---

## License

MIT — see [LICENSE](LICENSE).

Built by [Jack Danger](https://github.com/JackDanger) with [Claude](https://claude.ai).
