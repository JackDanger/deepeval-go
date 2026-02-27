// Package metrics defines the Metric interface and BaseMetric helper struct.
// All concrete metrics embed BaseMetric and implement the Metric interface.
package metrics

import (
	"context"
	"fmt"

	"github.com/jackdanger/deepeval-go/testcase"
)

// Metric is the interface every evaluation metric must implement.
type Metric interface {
	// Name returns the display name of this metric.
	Name() string

	// RequiredParams lists the LLMTestCase fields this metric needs.
	// Evaluate will return an error if any required field is zero-valued.
	RequiredParams() []testcase.Param

	// Measure computes the metric score for the given test case.
	// Returns the score in [0.0, 1.0] and an optional reason string.
	Measure(ctx context.Context, tc *testcase.LLMTestCase) (Result, error)
}

// Result holds the output of a single metric measurement.
type Result struct {
	// Score is in [0.0, 1.0].
	Score float64

	// Success reports whether Score >= Threshold.
	Success bool

	// Reason is the LLM's or algorithm's explanation for the score.
	Reason string

	// ScoreBreakdown holds per-statement or per-claim sub-scores.
	ScoreBreakdown map[string]float64

	// EvaluationCost is the estimated USD cost of LLM calls made.
	EvaluationCost float64
}

// BaseMetric provides default values shared by all metrics.
// Embed this in concrete metric structs.
type BaseMetric struct {
	// Threshold is the minimum score for the metric to be considered passing.
	// Default: 0.5 — matches Python deepeval.
	Threshold float64

	// StrictMode forces the score to be binary (1.0 pass / 0.0 fail) based
	// on whether it exceeds the threshold.
	StrictMode bool

	// IncludeReason requests that the metric populate Result.Reason.
	// Some metrics always include a reason regardless of this flag.
	IncludeReason bool
}

// DefaultThreshold is the default passing threshold across all metrics.
const DefaultThreshold = 0.5

// NewBaseMetric returns a BaseMetric with sensible defaults.
func NewBaseMetric() BaseMetric {
	return BaseMetric{
		Threshold:     DefaultThreshold,
		IncludeReason: true,
	}
}

// IsSuccessful returns true when score >= threshold.
func (b *BaseMetric) IsSuccessful(score float64) bool {
	return score >= b.Threshold
}

// MakeResult builds a Result, applying StrictMode if enabled.
func (b *BaseMetric) MakeResult(score float64, reason string, breakdown map[string]float64) Result {
	if b.StrictMode {
		if score >= b.Threshold {
			score = 1.0
		} else {
			score = 0.0
		}
	}
	return Result{
		Score:          score,
		Success:        score >= b.Threshold,
		Reason:         reason,
		ScoreBreakdown: breakdown,
	}
}

// ConversationalMetric is the interface for metrics that evaluate multi-turn
// conversations. It operates on a ConversationalTestCase rather than LLMTestCase.
type ConversationalMetric interface {
	// Name returns the display name of this metric.
	Name() string

	// MeasureConversation computes the metric score for a full conversation.
	MeasureConversation(ctx context.Context, tc *testcase.ConversationalTestCase) (Result, error)
}

// ValidateParams checks that required fields are non-zero on the test case.
func ValidateParams(tc *testcase.LLMTestCase, required []testcase.Param) error {
	for _, p := range required {
		switch p {
		case testcase.ParamInput:
			if tc.Input == "" {
				return fmt.Errorf("metric requires non-empty LLMTestCase.Input")
			}
		case testcase.ParamActualOutput:
			if tc.ActualOutput == "" {
				return fmt.Errorf("metric requires non-empty LLMTestCase.ActualOutput")
			}
		case testcase.ParamExpectedOutput:
			if tc.ExpectedOutput == "" {
				return fmt.Errorf("metric requires non-empty LLMTestCase.ExpectedOutput")
			}
		case testcase.ParamContext:
			if len(tc.Context) == 0 {
				return fmt.Errorf("metric requires non-empty LLMTestCase.Context")
			}
		case testcase.ParamRetrievalContext:
			if len(tc.RetrievalContext) == 0 {
				return fmt.Errorf("metric requires non-empty LLMTestCase.RetrievalContext")
			}
		}
	}
	return nil
}
