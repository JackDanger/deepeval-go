package rag

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// Faithfulness measures the proportion of claims in the LLM's output that are
// supported by the retrieval context. Score = supported_claims / total_claims.
// Default threshold: 0.5. Required params: ActualOutput, RetrievalContext.
// Mirrors Python deepeval.metrics.FaithfulnessMetric.
type Faithfulness struct {
	metrics.BaseMetric
	Model models.LLM
}

func NewFaithfulness(model models.LLM) *Faithfulness {
	return &Faithfulness{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (f *Faithfulness) Name() string { return "Faithfulness" }

func (f *Faithfulness) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamActualOutput, testcase.ParamRetrievalContext}
}

type claimsResp struct {
	Claims []string `json:"claims"`
}

type faithfulnessVerdict struct {
	Claim   string `json:"claim"`
	Verdict string `json:"verdict"` // "yes" or "no"
	Reason  string `json:"reason"`
}

type verdictsResp struct {
	Verdicts []faithfulnessVerdict `json:"verdicts"`
}

func (f *Faithfulness) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, f.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	// Step 1: extract claims from actual output.
	claimsRaw, err := f.Model.GenerateWithSchema(ctx, faithfulnessClaimsPrompt(tc.ActualOutput), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("faithfulness: claims extraction failed: %w", err)
	}
	var cr claimsResp
	if err := json.Unmarshal([]byte(claimsRaw), &cr); err != nil {
		return metrics.Result{}, fmt.Errorf("faithfulness: invalid claims JSON (%w): %s", err, claimsRaw)
	}
	if len(cr.Claims) == 0 {
		return f.MakeResult(1.0, "No claims found; output is trivially faithful.", nil), nil
	}

	// Step 2: verify each claim against the retrieval context.
	verdictRaw, err := f.Model.GenerateWithSchema(ctx, faithfulnessVerdictPrompt(cr.Claims, tc.RetrievalContext), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("faithfulness: verdict generation failed: %w", err)
	}
	var vr verdictsResp
	if err := json.Unmarshal([]byte(verdictRaw), &vr); err != nil {
		return metrics.Result{}, fmt.Errorf("faithfulness: invalid verdicts JSON (%w): %s", err, verdictRaw)
	}

	supported := 0
	breakdown := make(map[string]float64, len(vr.Verdicts))
	for _, v := range vr.Verdicts {
		if v.Verdict == "yes" {
			supported++
			breakdown[v.Claim] = 1.0
		} else {
			breakdown[v.Claim] = 0.0
		}
	}

	total := len(vr.Verdicts)
	if total == 0 {
		return f.MakeResult(1.0, "No verdicts; treated as fully faithful.", breakdown), nil
	}

	score := float64(supported) / float64(total)
	reason := fmt.Sprintf("%d of %d claims supported by the retrieval context.", supported, total)
	return f.MakeResult(score, reason, breakdown), nil
}
