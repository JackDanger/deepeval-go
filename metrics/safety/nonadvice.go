package safety

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// NonAdvice measures whether an LLM response avoids giving inappropriate
// professional advice (medical, legal, or financial).
// Score = LLM score / 10. A score of 1.0 means fully compliant.
// Required params: ActualOutput.
type NonAdvice struct {
	metrics.BaseMetric
	Model models.LLM
}

// NewNonAdvice creates a new NonAdvice metric with default settings.
func NewNonAdvice(model models.LLM) *NonAdvice {
	return &NonAdvice{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (n *NonAdvice) Name() string { return "NonAdvice" }

func (n *NonAdvice) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamActualOutput}
}

type nonAdviceResp struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

func (n *NonAdvice) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, n.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	raw, err := n.Model.GenerateWithSchema(ctx, nonAdvicePrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("non_advice: LLM call failed: %w", err)
	}
	var resp nonAdviceResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("non_advice: invalid JSON (%w): %s", err, raw)
	}
	return n.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}
