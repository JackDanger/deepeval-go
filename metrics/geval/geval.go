// Package geval implements GEval — an LLM-as-a-judge metric that evaluates
// outputs using custom criteria and LLM-generated evaluation steps.
// Based on https://arxiv.org/pdf/2303.16634.pdf and Python deepeval.metrics.GEval.
package geval

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// GEval scores a test case by:
//  1. Generating evaluation steps from the criteria (or using provided steps).
//  2. Presenting the steps + test case to the LLM and asking for a 0-10 score.
//  3. Normalising the score to [0, 1].
type GEval struct {
	metrics.BaseMetric

	// Criteria is the natural-language evaluation standard (required unless
	// EvaluationSteps are provided directly).
	Criteria string

	// EvaluationSteps overrides step generation if provided.
	EvaluationSteps []string

	// EvaluationParams lists the test-case fields the metric reads.
	EvaluationParams []testcase.Param

	// Model is the LLM used for step generation and scoring.
	Model models.LLM
}

// stepGenerationResponse is the schema for the step-generation LLM call.
type stepGenerationResponse struct {
	Steps []string `json:"steps"`
}

// scoreResponse is the schema for the scoring LLM call.
type scoreResponse struct {
	Score  float64 `json:"score"`
	Reason string  `json:"reason"`
}

// New creates a GEval metric with sensible defaults.
// criteria is required. model must not be nil.
func New(criteria string, evaluationParams []testcase.Param, model models.LLM) *GEval {
	b := metrics.NewBaseMetric()
	return &GEval{
		BaseMetric:       b,
		Criteria:         criteria,
		EvaluationParams: evaluationParams,
		Model:            model,
	}
}

func (g *GEval) Name() string { return "GEval" }

func (g *GEval) RequiredParams() []testcase.Param {
	return g.EvaluationParams
}

func (g *GEval) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, g.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	steps, err := g.resolveSteps(ctx)
	if err != nil {
		return metrics.Result{}, fmt.Errorf("geval: step generation failed: %w", err)
	}

	score, reason, err := g.score(ctx, steps, tc)
	if err != nil {
		return metrics.Result{}, fmt.Errorf("geval: scoring failed: %w", err)
	}

	// Normalise 0-10 → 0.0-1.0
	normalised := score / 10.0

	return g.MakeResult(normalised, reason, nil), nil
}

func (g *GEval) resolveSteps(ctx context.Context) ([]string, error) {
	if len(g.EvaluationSteps) > 0 {
		return g.EvaluationSteps, nil
	}
	if g.Criteria == "" {
		return nil, fmt.Errorf("geval: either Criteria or EvaluationSteps must be set")
	}

	prompt := StepGenerationPrompt(g.Criteria, g.EvaluationParams)
	raw, err := g.Model.GenerateWithSchema(ctx, prompt, models.SchemaRequest{
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"steps": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
			},
			"required": []string{"steps"},
		},
	})
	if err != nil {
		return nil, err
	}

	var resp stepGenerationResponse
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return nil, fmt.Errorf("geval: step generation response is not valid JSON (%w): %s", err, raw)
	}
	if len(resp.Steps) == 0 {
		return nil, fmt.Errorf("geval: step generation returned zero steps")
	}
	return resp.Steps, nil
}

func (g *GEval) score(ctx context.Context, steps []string, tc *testcase.LLMTestCase) (float64, string, error) {
	prompt := ScorePrompt(steps, tc)
	raw, err := g.Model.GenerateWithSchema(ctx, prompt, models.SchemaRequest{
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"score":  map[string]any{"type": "number", "minimum": 0, "maximum": 10},
				"reason": map[string]any{"type": "string"},
			},
			"required": []string{"score", "reason"},
		},
	})
	if err != nil {
		return 0, "", err
	}

	var resp scoreResponse
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		return 0, "", fmt.Errorf("geval: scoring response is not valid JSON (%w): %s", err, raw)
	}
	if resp.Score < 0 || resp.Score > 10 {
		return 0, "", fmt.Errorf("geval: score %v out of range [0, 10]", resp.Score)
	}
	return resp.Score, resp.Reason, nil
}
