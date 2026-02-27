package exactmatch_test

import (
	"context"
	"testing"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/metrics/exactmatch"
	"github.com/jackdanger/deepeval-go/testcase"
)

func tc(actual, expected string) *testcase.LLMTestCase {
	return &testcase.LLMTestCase{
		Input:          "q",
		ActualOutput:   actual,
		ExpectedOutput: expected,
	}
}

func TestExactMatchPass(t *testing.T) {
	m := exactmatch.New()
	r, err := m.Measure(context.Background(), tc("Paris", "Paris"))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r.Score != 1.0 {
		t.Errorf("score = %v, want 1.0", r.Score)
	}
	if !r.Success {
		t.Error("expected success")
	}
}

func TestExactMatchFail(t *testing.T) {
	m := exactmatch.New()
	r, err := m.Measure(context.Background(), tc("Paris", "London"))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r.Score != 0.0 {
		t.Errorf("score = %v, want 0.0", r.Score)
	}
	if r.Success {
		t.Error("expected failure")
	}
}

func TestExactMatchCaseInsensitive(t *testing.T) {
	m := exactmatch.New()
	m.CaseInsensitive = true

	r, err := m.Measure(context.Background(), tc("paris", "Paris"))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r.Score != 1.0 {
		t.Errorf("case-insensitive: score = %v, want 1.0", r.Score)
	}
}

func TestExactMatchCaseSensitiveByDefault(t *testing.T) {
	m := exactmatch.New()
	r, _ := m.Measure(context.Background(), tc("paris", "Paris"))
	if r.Score != 0.0 {
		t.Error("case-sensitive default: 'paris' != 'Paris' should fail")
	}
}

func TestExactMatchMissingExpectedOutput(t *testing.T) {
	m := exactmatch.New()
	tc := &testcase.LLMTestCase{ActualOutput: "a"} // no ExpectedOutput
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error for missing ExpectedOutput")
	}
}

func TestExactMatchStrictMode(t *testing.T) {
	m := exactmatch.New()
	m.StrictMode = true
	m.Threshold = 0.5

	// A matching case: score=1.0 stays 1.0 in strict mode.
	r, _ := m.Measure(context.Background(), tc("x", "x"))
	if r.Score != 1.0 {
		t.Errorf("strict pass score = %v", r.Score)
	}
}

func TestExactMatchImplementsMetric(t *testing.T) {
	var _ metrics.Metric = exactmatch.New()
}

func TestExactMatchName(t *testing.T) {
	if exactmatch.New().Name() != "ExactMatch" {
		t.Error("unexpected name")
	}
}

func TestExactMatchRequiredParams(t *testing.T) {
	params := exactmatch.New().RequiredParams()
	has := func(p testcase.Param) bool {
		for _, x := range params {
			if x == p {
				return true
			}
		}
		return false
	}
	if !has(testcase.ParamActualOutput) {
		t.Error("should require ActualOutput")
	}
	if !has(testcase.ParamExpectedOutput) {
		t.Error("should require ExpectedOutput")
	}
}
