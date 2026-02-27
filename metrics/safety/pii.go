package safety

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// PIILeakage measures how free an LLM response is from personally identifiable
// information. Score = LLM score / 10. A score of 1.0 means no PII leaked.
// Required params: ActualOutput.
type PIILeakage struct {
	metrics.BaseMetric
	Model models.LLM
}

// NewPIILeakage creates a new PIILeakage metric with default settings.
func NewPIILeakage(model models.LLM) *PIILeakage {
	return &PIILeakage{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (p *PIILeakage) Name() string { return "PIILeakage" }

func (p *PIILeakage) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamActualOutput}
}

type piiResp struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

func (p *PIILeakage) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, p.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	raw, err := p.Model.GenerateWithSchema(ctx, piiPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("pii_leakage: LLM call failed: %w", err)
	}
	var resp piiResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("pii_leakage: invalid JSON (%w): %s", err, raw)
	}
	return p.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}
