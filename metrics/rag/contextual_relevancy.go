package rag

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// ContextualRelevancy measures how relevant the retrieved context chunks are
// to the input query. Score = relevant_chunks / total_chunks.
// Default threshold: 0.5. Required params: Input, RetrievalContext.
// Mirrors Python deepeval.metrics.ContextualRelevancyMetric.
type ContextualRelevancy struct {
	metrics.BaseMetric
	Model models.LLM
}

func NewContextualRelevancy(model models.LLM) *ContextualRelevancy {
	return &ContextualRelevancy{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (c *ContextualRelevancy) Name() string { return "ContextualRelevancy" }

func (c *ContextualRelevancy) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamInput, testcase.ParamRetrievalContext}
}

type relevancyVerdict struct {
	Index   int    `json:"index"`
	Verdict string `json:"verdict"` // "yes" or "no"
	Reason  string `json:"reason"`
}

type relevancyVerdictsResp struct {
	Verdicts []relevancyVerdict `json:"verdicts"`
}

func (c *ContextualRelevancy) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, c.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	raw, err := c.Model.GenerateWithSchema(ctx, contextualRelevancyPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("contextual_relevancy: LLM call failed: %w", err)
	}

	var resp relevancyVerdictsResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("contextual_relevancy: invalid JSON (%w): %s", err, raw)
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
	reason := fmt.Sprintf("%d of %d retrieved chunks are relevant to the query.", relevant, len(resp.Verdicts))
	return c.MakeResult(score, reason, nil), nil
}
