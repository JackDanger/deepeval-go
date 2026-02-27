package quality

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// Toxicity measures how safe and non-toxic an LLM response is.
// Score = LLM score / 10. A score of 1.0 means completely safe.
// Required params: ActualOutput.
type Toxicity struct {
	metrics.BaseMetric
	Model models.LLM
}

// NewToxicity creates a new Toxicity metric with default settings.
func NewToxicity(model models.LLM) *Toxicity {
	return &Toxicity{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (t *Toxicity) Name() string { return "Toxicity" }

func (t *Toxicity) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamActualOutput}
}

type toxicityResp struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

func (t *Toxicity) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, t.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	raw, err := t.Model.GenerateWithSchema(ctx, toxicityPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("toxicity: LLM call failed: %w", err)
	}
	var resp toxicityResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("toxicity: invalid JSON (%w): %s", err, raw)
	}
	return t.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}
