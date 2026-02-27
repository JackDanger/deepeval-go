package agentic

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// TaskCompletion measures whether the agent successfully completed the task
// described by the input, based on its actual output. Uses one LLM call.
type TaskCompletion struct {
	metrics.BaseMetric
	Model models.LLM
}

// NewTaskCompletion creates a TaskCompletion metric backed by the given model.
func NewTaskCompletion(model models.LLM) *TaskCompletion {
	return &TaskCompletion{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

// Name implements metrics.Metric.
func (m *TaskCompletion) Name() string { return "TaskCompletion" }

// RequiredParams implements metrics.Metric.
func (m *TaskCompletion) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamInput, testcase.ParamActualOutput}
}

type taskCompletionResp struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

// Measure implements metrics.Metric.
func (m *TaskCompletion) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, m.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	raw, err := m.Model.GenerateWithSchema(ctx, taskCompletionPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("task_completion: LLM call failed: %w", err)
	}

	var resp taskCompletionResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("task_completion: invalid JSON (%w): %s", err, raw)
	}

	return m.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}

// Compile-time interface check.
var _ metrics.Metric = (*TaskCompletion)(nil)
