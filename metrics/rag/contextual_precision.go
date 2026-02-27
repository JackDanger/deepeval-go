package rag

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// ContextualPrecision measures the proportion of retrieved context chunks that
// are relevant (precision). Score = relevant_chunks / total_chunks.
// Default threshold: 0.5. Required params: Input, ExpectedOutput, RetrievalContext.
// Mirrors Python deepeval.metrics.ContextualPrecisionMetric.
type ContextualPrecision struct {
	metrics.BaseMetric
	Model models.LLM
}

func NewContextualPrecision(model models.LLM) *ContextualPrecision {
	return &ContextualPrecision{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (c *ContextualPrecision) Name() string { return "ContextualPrecision" }

func (c *ContextualPrecision) RequiredParams() []testcase.Param {
	return []testcase.Param{
		testcase.ParamInput,
		testcase.ParamExpectedOutput,
		testcase.ParamRetrievalContext,
	}
}

type precisionVerdict struct {
	Index   int    `json:"index"`
	Verdict string `json:"verdict"` // "yes" or "no"
	Reason  string `json:"reason"`
}

type precisionVerdictsResp struct {
	Verdicts []precisionVerdict `json:"verdicts"`
}

func (c *ContextualPrecision) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, c.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	raw, err := c.Model.GenerateWithSchema(ctx, contextualPrecisionPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("contextual_precision: LLM call failed: %w", err)
	}

	var resp precisionVerdictsResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("contextual_precision: invalid JSON (%w): %s", err, raw)
	}

	if len(resp.Verdicts) == 0 {
		return c.MakeResult(0.0, "No verdicts returned.", nil), nil
	}

	relevant := 0
	for _, v := range resp.Verdicts {
		if v.Verdict == "yes" {
			relevant++
		}
	}

	score := float64(relevant) / float64(len(resp.Verdicts))
	reason := fmt.Sprintf("%d of %d retrieved chunks are relevant.", relevant, len(resp.Verdicts))
	return c.MakeResult(score, reason, nil), nil
}
