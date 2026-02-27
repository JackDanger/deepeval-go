package evaluate_test

import (
	"context"
	"testing"

	"github.com/jackdanger/deepeval-go/evaluate"
	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/testcase"
)

// alwaysPass is a trivial metric that always returns 1.0.
type alwaysPass struct {
	metrics.BaseMetric
}

func (a *alwaysPass) Name() string { return "always-pass" }
func (a *alwaysPass) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamActualOutput}
}
func (a *alwaysPass) Measure(_ context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	return a.MakeResult(1.0, "always passes", nil), nil
}

// alwaysFail is a trivial metric that always returns 0.0.
type alwaysFail struct {
	metrics.BaseMetric
}

func (a *alwaysFail) Name() string { return "always-fail" }
func (a *alwaysFail) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamActualOutput}
}
func (a *alwaysFail) Measure(_ context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	return a.MakeResult(0.0, "always fails", nil), nil
}

func newTC(input, output string) *testcase.LLMTestCase {
	return &testcase.LLMTestCase{Input: input, ActualOutput: output}
}

func TestRunAllPass(t *testing.T) {
	tcs := []*testcase.LLMTestCase{
		newTC("q1", "a1"),
		newTC("q2", "a2"),
	}
	ms := []metrics.Metric{&alwaysPass{metrics.NewBaseMetric()}}

	result := evaluate.Run(context.Background(), tcs, ms)

	if !result.Success {
		t.Error("expected overall success")
	}
	if len(result.TestResults) != 2 {
		t.Errorf("TestResults len = %d, want 2", len(result.TestResults))
	}
	for _, tr := range result.TestResults {
		if !tr.Success {
			t.Errorf("test result for %q should be successful", tr.TestCase.Input)
		}
	}
}

func TestRunWithFailure(t *testing.T) {
	tcs := []*testcase.LLMTestCase{newTC("q1", "a1")}
	ms := []metrics.Metric{&alwaysFail{metrics.NewBaseMetric()}}

	result := evaluate.Run(context.Background(), tcs, ms)

	if result.Success {
		t.Error("expected overall failure")
	}
	if result.TestResults[0].Success {
		t.Error("expected individual test failure")
	}
}

func TestRunMixedMetrics(t *testing.T) {
	tc := newTC("q1", "a1")
	ms := []metrics.Metric{
		&alwaysPass{metrics.NewBaseMetric()},
		&alwaysFail{metrics.NewBaseMetric()},
	}

	result := evaluate.Run(context.Background(), []*testcase.LLMTestCase{tc}, ms)

	if result.Success {
		t.Error("expected failure when any metric fails")
	}

	tr := result.TestResults[0]
	if tr.MetricResults[0].Result.Score != 1.0 {
		t.Errorf("first metric score = %v, want 1.0", tr.MetricResults[0].Result.Score)
	}
	if tr.MetricResults[1].Result.Score != 0.0 {
		t.Errorf("second metric score = %v, want 0.0", tr.MetricResults[1].Result.Score)
	}
}

func TestAssertPasses(t *testing.T) {
	tc := newTC("q", "a")
	ms := []metrics.Metric{&alwaysPass{metrics.NewBaseMetric()}}
	// Should not call t.Error
	evaluate.Assert(t, context.Background(), tc, ms)
}

func TestRunConcurrent(t *testing.T) {
	const n = 50
	tcs := make([]*testcase.LLMTestCase, n)
	for i := range tcs {
		tcs[i] = newTC("q", "a")
	}
	ms := []metrics.Metric{&alwaysPass{metrics.NewBaseMetric()}}

	result := evaluate.Run(context.Background(), tcs, ms, evaluate.Config{Concurrency: 10})

	if !result.Success {
		t.Error("expected success")
	}
	if len(result.TestResults) != n {
		t.Errorf("got %d results, want %d", len(result.TestResults), n)
	}
}

func TestRunSequential(t *testing.T) {
	tcs := []*testcase.LLMTestCase{newTC("q1", "a1"), newTC("q2", "a2")}
	ms := []metrics.Metric{&alwaysPass{metrics.NewBaseMetric()}}

	result := evaluate.Run(context.Background(), tcs, ms, evaluate.Config{Concurrency: 1})
	if len(result.TestResults) != 2 {
		t.Errorf("sequential: got %d results, want 2", len(result.TestResults))
	}
}

func TestSummary(t *testing.T) {
	tcs := []*testcase.LLMTestCase{newTC("q1", "a1"), newTC("q2", "a2")}
	ms := []metrics.Metric{
		&alwaysPass{metrics.NewBaseMetric()},
		&alwaysFail{metrics.NewBaseMetric()},
	}

	result := evaluate.Run(context.Background(), tcs, ms)
	s := evaluate.Summary(result)

	if s == "" {
		t.Fatal("summary should not be empty")
	}
	t.Logf("Summary: %s", s)
}
