package agentic

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// ArgumentCorrectness evaluates whether the arguments passed to each tool call
// match what was expected. Uses one LLM call with structured output.
type ArgumentCorrectness struct {
	metrics.BaseMetric
	Model models.LLM
}

// NewArgumentCorrectness creates an ArgumentCorrectness metric backed by the given model.
func NewArgumentCorrectness(model models.LLM) *ArgumentCorrectness {
	return &ArgumentCorrectness{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

// Name implements metrics.Metric.
func (m *ArgumentCorrectness) Name() string { return "ArgumentCorrectness" }

// RequiredParams implements metrics.Metric.
// Tool validation is done inline rather than through ValidateParams.
func (m *ArgumentCorrectness) RequiredParams() []testcase.Param { return []testcase.Param{} }

type argVerdict struct {
	Tool    string `json:"tool"`
	Verdict string `json:"verdict"` // "yes" or "no"
	Reason  string `json:"reason"`
}

type argCorrectnessResp struct {
	Verdicts []argVerdict `json:"verdicts"`
}

// Measure implements metrics.Metric.
func (m *ArgumentCorrectness) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if len(tc.ToolsCalled) == 0 {
		return metrics.Result{}, fmt.Errorf("argument_correctness: requires non-empty ToolsCalled")
	}
	if len(tc.ExpectedTools) == 0 {
		return metrics.Result{}, fmt.Errorf("argument_correctness: requires non-empty ExpectedTools")
	}

	raw, err := m.Model.GenerateWithSchema(ctx, argumentCorrectnessPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("argument_correctness: LLM call failed: %w", err)
	}

	var resp argCorrectnessResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("argument_correctness: invalid JSON (%w): %s", err, raw)
	}

	total := len(resp.Verdicts)
	if total == 0 {
		return metrics.Result{}, fmt.Errorf("argument_correctness: LLM returned no verdicts")
	}

	yesCount := 0
	breakdown := make(map[string]float64, total)
	for _, v := range resp.Verdicts {
		if v.Verdict == "yes" {
			yesCount++
			breakdown[v.Tool] = 1.0
		} else {
			breakdown[v.Tool] = 0.0
		}
	}

	score := float64(yesCount) / float64(total)

	// Collect reasons for the overall reason string.
	reasonParts := make([]string, 0, total)
	for _, v := range resp.Verdicts {
		if v.Reason != "" {
			reasonParts = append(reasonParts, fmt.Sprintf("%s: %s", v.Tool, v.Reason))
		}
	}
	reason := fmt.Sprintf("%d of %d tool argument sets matched.", yesCount, total)

	return m.MakeResult(score, reason, breakdown), nil
}

// Compile-time interface check.
var _ metrics.Metric = (*ArgumentCorrectness)(nil)
