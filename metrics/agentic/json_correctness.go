package agentic

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/testcase"
)

// JsonCorrectness checks whether the agent's actual output is valid JSON.
// No LLM is needed — this is a pure algorithmic metric.
type JsonCorrectness struct {
	metrics.BaseMetric
}

// NewJsonCorrectness creates a JsonCorrectness metric with default settings.
func NewJsonCorrectness() *JsonCorrectness {
	return &JsonCorrectness{BaseMetric: metrics.NewBaseMetric()}
}

// Name implements metrics.Metric.
func (m *JsonCorrectness) Name() string { return "JsonCorrectness" }

// RequiredParams implements metrics.Metric.
func (m *JsonCorrectness) RequiredParams() []testcase.Param {
	return []testcase.Param{testcase.ParamActualOutput}
}

// Measure implements metrics.Metric.
func (m *JsonCorrectness) Measure(_ context.Context, tc *testcase.LLMTestCase) (metrics.Result, error) {
	if err := metrics.ValidateParams(tc, m.RequiredParams()); err != nil {
		return metrics.Result{}, err
	}

	var v any
	if err := json.Unmarshal([]byte(tc.ActualOutput), &v); err != nil {
		reason := fmt.Sprintf("Output is not valid JSON: %s", err.Error())
		return m.MakeResult(0.0, reason, nil), nil
	}

	return m.MakeResult(1.0, "Output is valid JSON.", nil), nil
}

// Compile-time interface check.
var _ metrics.Metric = (*JsonCorrectness)(nil)
