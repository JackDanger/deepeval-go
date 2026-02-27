package rag

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// ContextualRecall measures the proportion of expected-output sentences that
// can be attributed to the retrieval context. Score = supported / total sentences.
// Default threshold: 0.5. Required params: ExpectedOutput, RetrievalContext.
// Mirrors Python deepeval.metrics.ContextualRecallMetric.
type ContextualRecall struct {
	metrics.BaseMetric
	Model models.LLM
}

func NewContextualRecall(model models.LLM) *ContextualRecall {
	return &ContextualRecall{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (c *ContextualRecall) Name() string { return "ContextualRecall" }

func (c *ContextualRecall) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamExpectedOutput, testcase.ParamRetrievalContext}
}

type recallVerdict struct {
	Sentence string `json:"sentence"`
	Verdict  string `json:"verdict"` // "yes" or "no"
	Reason   string `json:"reason"`
}

type recallVerdictsResp struct {
	Verdicts []recallVerdict `json:"verdicts"`
}

func (c *ContextualRecall) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, c.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	raw, err := c.Model.GenerateWithSchema(ctx, contextualRecallPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("contextual_recall: LLM call failed: %w", err)
	}

	var resp recallVerdictsResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("contextual_recall: invalid JSON (%w): %s", err, raw)
	}

	if len(resp.Verdicts) == 0 {
		return c.MakeResult(0.0, "No verdicts returned.", nil), nil
	}

	supported := 0
	for _, v := range resp.Verdicts {
		if v.Verdict == "yes" {
			supported++
		}
	}

	score := float64(supported) / float64(len(resp.Verdicts))
	reason := fmt.Sprintf("%d of %d expected-output sentences supported by the context.", supported, len(resp.Verdicts))
	return c.MakeResult(score, reason, nil), nil
}
