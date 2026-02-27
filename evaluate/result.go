// Package evaluate provides the top-level evaluation runner.
package evaluate

import (
	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/testcase"
)

// TestResult holds the outcome of evaluating a single test case against all metrics.
type TestResult struct {
	TestCase      *testcase.LLMTestCase
	MetricResults []MetricResult
	Success       bool // true when ALL metrics passed
}

// MetricResult ties a metric name to its Result.
type MetricResult struct {
	MetricName string
	Result     metrics.Result
	Error      error // non-nil when the metric errored instead of scoring
}

// Result is the top-level return value of evaluate.Run.
type Result struct {
	TestResults []TestResult
	Success     bool   // true when all TestResults succeeded
	RunID       string // optional identifier for this evaluation run
}
