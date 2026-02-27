// Package agentic provides metrics for evaluating LLM agent behaviour,
// including tool usage, task completion, and instruction following.
package agentic

import (
	"context"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/testcase"
)

// ToolCorrectness measures how accurately the agent called the expected tools,
// using Jaccard similarity between the sets of expected and actual tool names.
// No LLM is needed — this is a pure algorithmic metric.
type ToolCorrectness struct {
	metrics.BaseMetric
}

// NewToolCorrectness creates a ToolCorrectness metric with default settings.
func NewToolCorrectness() *ToolCorrectness {
	return &ToolCorrectness{BaseMetric: metrics.NewBaseMetric()}
}

// Name implements metrics.Metric.
func (m *ToolCorrectness) Name() string { return "ToolCorrectness" }

// RequiredParams implements metrics.Metric.
// Tool validation is done inline rather than through ValidateParams.
func (m *ToolCorrectness) RequiredParams() []testcase.Param { return []testcase.Param{} }

// Measure implements metrics.Metric.
func (m *ToolCorrectness) Measure(_ context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if len(tc.ExpectedTools) == 0 {
		return metrics.Result{}, fmt.Errorf("tool_correctness: requires non-empty ExpectedTools")
	}

	expected := make(map[string]struct{}, len(tc.ExpectedTools))
	for _, t := range tc.ExpectedTools {
		expected[t.Name] = struct{}{}
	}

	actual := make(map[string]struct{}, len(tc.ToolsCalled))
	for _, t := range tc.ToolsCalled {
		actual[t.Name] = struct{}{}
	}

	// Intersection: tools that appear in both sets.
	intersection := 0
	for name := range expected {
		if _, ok := actual[name]; ok {
			intersection++
		}
	}

	// Union: all unique tool names across both sets.
	union := make(map[string]struct{}, len(expected)+len(actual))
	for name := range expected {
		union[name] = struct{}{}
	}
	for name := range actual {
		union[name] = struct{}{}
	}
	unionSize := len(union)

	var score float64
	if unionSize == 0 {
		score = 1.0
	} else {
		score = float64(intersection) / float64(unionSize)
	}

	// Build per-tool breakdown.
	breakdown := make(map[string]float64, unionSize)
	for name := range union {
		_, inExpected := expected[name]
		_, inActual := actual[name]
		if inExpected && inActual {
			breakdown[name] = 1.0
		} else {
			breakdown[name] = 0.0
		}
	}

	reason := fmt.Sprintf("%d of %d expected tools called correctly.", intersection, len(expected))
	return m.MakeResult(score, reason, breakdown), nil
}

// Compile-time interface check.
var _ metrics.Metric = (*ToolCorrectness)(nil)
