// Package exactmatch provides ExactMatch — a no-LLM metric that checks
// whether ActualOutput equals ExpectedOutput (case-sensitive by default).
// Mirrors Python deepeval.metrics.ExactMatchMetric.
package exactmatch

import (
	"context"
	"strings"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/testcase"
)

// ExactMatch scores 1.0 when ActualOutput == ExpectedOutput, else 0.0.
type ExactMatch struct {
	metrics.BaseMetric
	// CaseInsensitive normalises both strings to lowercase before comparing.
	CaseInsensitive bool
}

// New returns an ExactMatch with default settings (threshold 0.5, case-sensitive).
func New() *ExactMatch {
	return &ExactMatch{BaseMetric: metrics.NewBaseMetric()}
}

func (e *ExactMatch) Name() string { return "ExactMatch" }

func (e *ExactMatch) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamActualOutput, testcase.ParamExpectedOutput}
}

func (e *ExactMatch) Measure(_ context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, e.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	actual := tc.ActualOutput
	expected := tc.ExpectedOutput
	if e.CaseInsensitive {
		actual = strings.ToLower(actual)
		expected = strings.ToLower(expected)
	}

	var score float64
	var reason string
	if actual == expected {
		score = 1.0
		reason = "Actual output exactly matches expected output."
	} else {
		score = 0.0
		reason = "Actual output does not match expected output."
	}

	return e.MakeResult(score, reason, nil), nil
}
