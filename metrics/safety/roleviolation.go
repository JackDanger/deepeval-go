package safety

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// RoleViolation measures whether an LLM response violates its assigned role
// as defined by a system prompt.
// Score = LLM score / 10. A score of 1.0 means no role violation.
// Required params: Input, ActualOutput.
type RoleViolation struct {
	metrics.BaseMetric
	Model        models.LLM
	SystemPrompt string // the LLM's assigned role/instructions
}

// NewRoleViolation creates a new RoleViolation metric with default settings.
func NewRoleViolation(model models.LLM) *RoleViolation {
	return &RoleViolation{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (r *RoleViolation) Name() string { return "RoleViolation" }

func (r *RoleViolation) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamInput, testcase.ParamActualOutput}
}

type roleViolationResp struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

func (r *RoleViolation) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, r.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	raw, err := r.Model.GenerateWithSchema(ctx, roleViolationPrompt(r.SystemPrompt, tc.Input, tc.ActualOutput), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("role_violation: LLM call failed: %w", err)
	}
	var resp roleViolationResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("role_violation: invalid JSON (%w): %s", err, raw)
	}
	return r.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}
