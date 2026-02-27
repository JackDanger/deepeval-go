package evaluate

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/testcase"
)

// Config controls evaluation behaviour.
type Config struct {
	// Concurrency is the number of test cases evaluated in parallel.
	// 0 means evaluate all test cases concurrently (default).
	// 1 means sequential evaluation.
	Concurrency int
}

// Run evaluates each test case against all provided metrics.
// Test cases are evaluated concurrently (controlled by cfg.Concurrency).
// Metric errors are captured in MetricResult.Error — Run never panics.
func Run(ctx context.Context, testCases []*testcase.LLMTestCase, ms []metrics.Metric, cfgs ...Config) Result {
	cfg := Config{}
	if len(cfgs) > 0 {
		cfg = cfgs[0]
	}
	concurrency := cfg.Concurrency
	if concurrency <= 0 {
		concurrency = len(testCases)
	}
	if concurrency == 0 {
		return Result{Success: true}
	}

	type indexed struct {
		i  int
		tr TestResult
	}

	sem := make(chan struct{}, concurrency)
	results := make([]TestResult, len(testCases))
	var wg sync.WaitGroup

	out := make(chan indexed, len(testCases))

	for i, tc := range testCases {
		wg.Add(1)
		sem <- struct{}{}
		go func(idx int, tc *testcase.LLMTestCase) {
			defer wg.Done()
			defer func() { <-sem }()
			out <- indexed{i: idx, tr: evaluateOne(ctx, tc, ms)}
		}(i, tc)
	}

	go func() {
		wg.Wait()
		close(out)
	}()

	for r := range out {
		results[r.i] = r.tr
	}

	allPass := true
	for _, tr := range results {
		if !tr.Success {
			allPass = false
			break
		}
	}

	return Result{
		TestResults: results,
		Success:     allPass,
	}
}

func evaluateOne(ctx context.Context, tc *testcase.LLMTestCase, ms []metrics.Metric) TestResult {
	metricResults := make([]MetricResult, len(ms))
	allPass := true

	for i, m := range ms {
		r, err := m.Measure(ctx, tc)
		metricResults[i] = MetricResult{
			MetricName: m.Name(),
			Result:     r,
			Error:      err,
		}
		if err != nil || !r.Success {
			allPass = false
		}
	}

	return TestResult{
		TestCase:      tc,
		MetricResults: metricResults,
		Success:       allPass,
	}
}

// Assert runs the metrics against tc and calls t.Error for each failure.
// Use this inside go test functions as a drop-in for Python's assert_test.
func Assert(t *testing.T, ctx context.Context, tc *testcase.LLMTestCase, ms []metrics.Metric) {
	t.Helper()
	result := evaluateOne(ctx, tc, ms)
	for _, mr := range result.MetricResults {
		if mr.Error != nil {
			t.Errorf("metric %q errored: %v", mr.MetricName, mr.Error)
			continue
		}
		if !mr.Result.Success {
			t.Errorf("metric %q failed: score=%.3f reason=%q",
				mr.MetricName, mr.Result.Score, mr.Result.Reason)
		}
	}
}

// AssertAll is like Assert but takes a pre-built Result (for use after Run).
func AssertAll(t *testing.T, result Result) {
	t.Helper()
	for _, tr := range result.TestResults {
		for _, mr := range tr.MetricResults {
			if mr.Error != nil {
				t.Errorf("metric %q errored: %v", mr.MetricName, mr.Error)
				continue
			}
			if !mr.Result.Success {
				t.Errorf("metric %q failed on input %q: score=%.3f reason=%q",
					mr.MetricName, tr.TestCase.Input, mr.Result.Score, mr.Result.Reason)
			}
		}
	}
}

// Summary returns a human-readable summary of the evaluation result.
func Summary(result Result) string {
	pass, fail, errs := 0, 0, 0
	for _, tr := range result.TestResults {
		for _, mr := range tr.MetricResults {
			switch {
			case mr.Error != nil:
				errs++
			case mr.Result.Success:
				pass++
			default:
				fail++
			}
		}
	}
	return fmt.Sprintf("passed=%d failed=%d errors=%d total_cases=%d",
		pass, fail, errs, len(result.TestResults))
}
