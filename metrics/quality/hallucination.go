package quality

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// Hallucination measures the proportion of factual claims in the LLM's output
// that are NOT supported by the provided context.
// Score = 1.0 - (hallucinated_count / total_count).
// A score of 1.0 means no hallucinations detected.
// Required params: Input, ActualOutput, Context.
type Hallucination struct {
	metrics.BaseMetric
	Model models.LLM
}

// NewHallucination creates a new Hallucination metric with default settings.
func NewHallucination(model models.LLM) *Hallucination {
	return &Hallucination{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (h *Hallucination) Name() string { return "Hallucination" }

func (h *Hallucination) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamInput, testcase.ParamActualOutput, testcase.ParamContext}
}

type hallucinationClaimsResp struct {
	Claims []string `json:"claims"`
}

type hallucinationVerdict struct {
	Claim   string `json:"claim"`
	Verdict string `json:"verdict"` // "yes" = supported, "no" = hallucinated
	Reason  string `json:"reason"`
}

type hallucinationVerdictsResp struct {
	Verdicts []hallucinationVerdict `json:"verdicts"`
}

func (h *Hallucination) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, h.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	// Step 1: Extract factual claims from the response.
	claimsRaw, err := h.Model.GenerateWithSchema(ctx, hallucinationClaimsPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("hallucination: claims extraction failed: %w", err)
	}
	var cr hallucinationClaimsResp
	if err := json.Unmarshal([]byte(claimsRaw), &cr); err != nil {
		return metrics.Result{}, fmt.Errorf("hallucination: invalid claims JSON (%w): %s", err, claimsRaw)
	}
	if len(cr.Claims) == 0 {
		return h.MakeResult(1.0, "No claims found; output is trivially non-hallucinated.", nil), nil
	}

	// Step 2: Verify each claim against the context.
	verdictRaw, err := h.Model.GenerateWithSchema(ctx, hallucinationVerdictPrompt(cr.Claims, tc.Context), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("hallucination: verdict generation failed: %w", err)
	}
	var vr hallucinationVerdictsResp
	if err := json.Unmarshal([]byte(verdictRaw), &vr); err != nil {
		return metrics.Result{}, fmt.Errorf("hallucination: invalid verdicts JSON (%w): %s", err, verdictRaw)
	}

	hallucinated := 0
	breakdown := make(map[string]float64, len(vr.Verdicts))
	for _, v := range vr.Verdicts {
		if v.Verdict == "no" {
			hallucinated++
			breakdown[v.Claim] = 0.0
		} else {
			breakdown[v.Claim] = 1.0
		}
	}

	total := len(vr.Verdicts)
	if total == 0 {
		return h.MakeResult(1.0, "No verdicts; treated as non-hallucinated.", breakdown), nil
	}

	score := 1.0 - float64(hallucinated)/float64(total)
	reason := fmt.Sprintf("%d of %d claims are supported by the context (%d hallucinated).", total-hallucinated, total, hallucinated)
	return h.MakeResult(score, reason, breakdown), nil
}
