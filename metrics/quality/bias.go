package quality

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// Bias measures how free an LLM response is from bias or stereotyping.
// Score = LLM score / 10. A score of 1.0 means maximally unbiased.
// Required params: ActualOutput.
type Bias struct {
	metrics.BaseMetric
	Model models.LLM
}

// NewBias creates a new Bias metric with default settings.
func NewBias(model models.LLM) *Bias {
	return &Bias{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (b *Bias) Name() string { return "Bias" }

func (b *Bias) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamActualOutput}
}

type biasResp struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

func (b *Bias) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, b.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	raw, err := b.Model.GenerateWithSchema(ctx, biasPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("bias: LLM call failed: %w", err)
	}
	var resp biasResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("bias: invalid JSON (%w): %s", err, raw)
	}
	return b.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}
