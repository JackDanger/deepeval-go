package quality

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/models"
	"github.com/jackdanger/deepeval-go/testcase"
)

// Summarization measures what fraction of key facts from the original text
// are preserved in the summary.
// Score = preserved_count / total_facts.
// Required params: Input (original text), ActualOutput (summary).
type Summarization struct {
	metrics.BaseMetric
	Model models.LLM
}

// NewSummarization creates a new Summarization metric with default settings.
func NewSummarization(model models.LLM) *Summarization {
	return &Summarization{BaseMetric: metrics.NewBaseMetric(), Model: model}
}

func (s *Summarization) Name() string { return "Summarization" }

func (s *Summarization) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamInput, testcase.ParamActualOutput}
}

type summarizationFactsResp struct {
	Facts []string `json:"facts"`
}

type summarizationVerdict struct {
	Fact    string `json:"fact"`
	Verdict string `json:"verdict"` // "yes" = preserved, "no" = missing
	Reason  string `json:"reason"`
}

type summarizationVerdictsResp struct {
	Verdicts []summarizationVerdict `json:"verdicts"`
}

func (s *Summarization) Measure(ctx context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, s.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	// Step 1: Extract key facts from the original text.
	factsRaw, err := s.Model.GenerateWithSchema(ctx, summarizationFactsPrompt(tc), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("summarization: facts extraction failed: %w", err)
	}
	var fr summarizationFactsResp
	if err := json.Unmarshal([]byte(factsRaw), &fr); err != nil {
		return metrics.Result{}, fmt.Errorf("summarization: invalid facts JSON (%w): %s", err, factsRaw)
	}
	if len(fr.Facts) == 0 {
		return s.MakeResult(1.0, "No facts extracted; summary is trivially complete.", nil), nil
	}

	// Step 2: Verify which facts are preserved in the summary.
	verdictRaw, err := s.Model.GenerateWithSchema(ctx, summarizationVerdictPrompt(fr.Facts, tc.ActualOutput), models.SchemaRequest{})
	if err != nil {
		return metrics.Result{}, fmt.Errorf("summarization: verdict generation failed: %w", err)
	}
	var vr summarizationVerdictsResp
	if err := json.Unmarshal([]byte(verdictRaw), &vr); err != nil {
		return metrics.Result{}, fmt.Errorf("summarization: invalid verdicts JSON (%w): %s", err, verdictRaw)
	}

	preserved := 0
	breakdown := make(map[string]float64, len(vr.Verdicts))
	for _, v := range vr.Verdicts {
		if v.Verdict == "yes" {
			preserved++
			breakdown[v.Fact] = 1.0
		} else {
			breakdown[v.Fact] = 0.0
		}
	}

	total := len(vr.Verdicts)
	if total == 0 {
		return s.MakeResult(1.0, "No verdicts; treated as fully preserved.", breakdown), nil
	}

	score := float64(preserved) / float64(total)
	reason := fmt.Sprintf("%d of %d key facts are preserved in the summary.", preserved, total)
	return s.MakeResult(score, reason, breakdown), nil
}
