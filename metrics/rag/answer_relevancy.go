package rag

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// AnswerRelevancy measures how relevant the LLM's response is to the input query.
// Default threshold: 0.5. Required params: Input, ActualOutput.
// Mirrors Python deepeval.metrics.AnswerRelevancyMetric.
type AnswerRelevancy struct {
	metrics.BaseMetric
	Model models.LLM
}

// NewAnswerRelevancy creates an AnswerRelevancy metric with default settings.
func NewAnswerRelevancy(model models.LLM) *AnswerRelevancy {
	return &AnswerRelevancy{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (a *AnswerRelevancy) Name() string { return "AnswerRelevancy" }

func (a *AnswerRelevancy) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamInput, testcase.ParamActualOutput}
}

type answerRelevancyResp struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

func (a *AnswerRelevancy) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, a.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	raw, err := a.Model.GenerateWithSchema(ctx, answerRelevancyPrompt(tc), models.SchemaRequest{
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"score": map[string]any{"type": "number"}, "reason": map[string]any{"type": "string"}},
			"required":   []string{"score", "reason"},
		},
	})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("answer_relevancy: LLM call failed: %w", err)
	}

	var resp answerRelevancyResp
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return metrics.Result{}, fmt.Errorf("answer_relevancy: invalid JSON response (%w): %s", err, raw)
	}

	return a.MakeResult(resp.Score/10.0, resp.Reason, nil), nil
}
