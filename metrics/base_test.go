package metrics_test

import (
	"testing"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/testcase"
)

func TestNewBaseMetricDefaults(t *testing.T) {
	b := metrics.NewBaseMetric()
	if b.Threshold != metrics.DefaultThreshold {
		t.Errorf("Threshold = %v, want %v", b.Threshold, metrics.DefaultThreshold)
	}
	if !b.IncludeReason {
		t.Error("IncludeReason should default to true")
	}
}

func TestIsSuccessful(t *testing.T) {
	b := metrics.NewBaseMetric()
	b.Threshold = 0.5

	if !b.IsSuccessful(0.5) {
		t.Error("0.5 >= 0.5 should be successful")
	}
	if !b.IsSuccessful(0.8) {
		t.Error("0.8 >= 0.5 should be successful")
	}
	if b.IsSuccessful(0.4) {
		t.Error("0.4 < 0.5 should not be successful")
	}
}

func TestMakeResultStrictMode(t *testing.T) {
	b := metrics.BaseMetric{Threshold: 0.5, StrictMode: true}

	r := b.MakeResult(0.7, "looks good", nil)
	if r.Score != 1.0 {
		t.Errorf("strict pass: score = %v, want 1.0", r.Score)
	}
	if !r.Success {
		t.Error("strict pass: expected success")
	}

	r = b.MakeResult(0.3, "not great", nil)
	if r.Score != 0.0 {
		t.Errorf("strict fail: score = %v, want 0.0", r.Score)
	}
	if r.Success {
		t.Error("strict fail: expected failure")
	}
}

func TestMakeResultNonStrict(t *testing.T) {
	b := metrics.BaseMetric{Threshold: 0.5, StrictMode: false}
	r := b.MakeResult(0.75, "reason", map[string]float64{"a": 0.75})

	if r.Score != 0.75 {
		t.Errorf("score = %v, want 0.75", r.Score)
	}
	if r.Reason != "reason" {
		t.Errorf("reason = %q", r.Reason)
	}
	if r.ScoreBreakdown["a"] != 0.75 {
		t.Errorf("breakdown a = %v", r.ScoreBreakdown["a"])
	}
}

func TestValidateParams(t *testing.T) {
	tc := &testcase.LLMTestCase{
		Input:        "q",
		ActualOutput: "a",
	}

	// Should pass for params that are present.
	if err := metrics.ValidateParams(tc, []testcase.Param{
		testcase.ParamInput, testcase.ParamActualOutput,
	}); err != nil {
		t.Errorf("unexpected error: %v", err)
	}

	// Should fail for missing param.
	if err := metrics.ValidateParams(tc, []testcase.Param{
		testcase.ParamExpectedOutput,
	}); err == nil {
		t.Error("expected error for missing ExpectedOutput")
	}

	if err := metrics.ValidateParams(tc, []testcase.Param{
		testcase.ParamRetrievalContext,
	}); err == nil {
		t.Error("expected error for missing RetrievalContext")
	}
}
