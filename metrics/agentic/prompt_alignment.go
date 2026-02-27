package agentic

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// PromptAlignment measures how well the agent's actual output follows a set
// of specific instructions it was given. Uses one LLM call.
type PromptAlignment struct {
	metrics.BaseMetric
	Model        models.LLM
	Instructions []string // the specific instructions the LLM was given
}

// NewPromptAlignment creates a PromptAlignment metric backed by the given model.
func NewPromptAlignment(model models.LLM) *PromptAlignment {
	return &PromptAlignment{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

// Name implements metrics.Metric.
func (m *PromptAlignment) Name() string { return "PromptAlignment" }

// RequiredParams implements metrics.Metric.
func (m *PromptAlignment) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamInput, testcase.ParamActualOutput}
}

type promptAlignmentResp struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

// Measure implements metrics.Metric.
func (m *PromptAlignment) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, m.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	raw, err := m.Model.GenerateWithSchema(ctx, promptAlignmentPrompt(tc, m.Instructions), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("prompt_alignment: LLM call failed: %w", err)
	}

	var resp promptAlignmentResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("prompt_alignment: invalid JSON (%w): %s", err, raw)
	}

	return m.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}

// Compile-time interface check.
var _ metrics.Metric = (*PromptAlignment)(nil)
