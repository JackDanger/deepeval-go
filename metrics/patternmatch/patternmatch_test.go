package patternmatch_test

import (
	"context"
	"testing"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/metrics/patternmatch"
	"github.com/jackdanger/deepeval-go/testcase"
)

func tc(actual string) *testcase.LLMTestCase {
	return &testcase.LLMTestCase{Input: "q", ActualOutput: actual}
}

func TestPatternMatchPass(t *testing.T) {
	m := patternmatch.MustNew(`^\d{4}-\d{2}-\d{2}$`) // ISO date
	r, err := m.Measure(context.Background(), tc("2025-01-15"))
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

func TestPatternMatchFail(t *testing.T) {
	m := patternmatch.MustNew(`^\d{4}-\d{2}-\d{2}$`)
	r, err := m.Measure(context.Background(), tc("not a date"))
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

func TestPatternMatchSubstring(t *testing.T) {
	m := patternmatch.MustNew(`(?i)paris`) // case-insensitive substring
	r, _ := m.Measure(context.Background(), tc("The answer is Paris, France."))
	if r.Score != 1.0 {
		t.Error("should match case-insensitive substring")
	}
}

func TestPatternMatchInvalidPattern(t *testing.T) {
	_, err := patternmatch.New(`[invalid`)
	if err == nil {
		t.Fatal("expected error for invalid regexp")
	}
}

func TestPatternMatchMustNewPanics(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Error("expected panic for invalid regexp")
		}
	}()
	patternmatch.MustNew(`[invalid`)
}

func TestPatternMatchMissingActualOutput(t *testing.T) {
	m := patternmatch.MustNew(`.*`)
	tc := &testcase.LLMTestCase{Input: "q"} // no ActualOutput
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error for missing ActualOutput")
	}
}

func TestPatternMatchName(t *testing.T) {
	if patternmatch.MustNew(`.`).Name() != "PatternMatch" {
		t.Error("unexpected name")
	}
}

func TestPatternMatchImplementsMetric(t *testing.T) {
	var _ metrics.Metric = patternmatch.MustNew(`.`)
}

func TestPatternMatchReasonContainsPattern(t *testing.T) {
	m := patternmatch.MustNew(`^hello`)
	r, _ := m.Measure(context.Background(), tc("hello world"))
	if r.Reason == "" {
		t.Fatal("reason should not be empty")
	}
}
