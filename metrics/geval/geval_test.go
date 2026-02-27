package geval_test

import (
	"context"
	"testing"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/metrics/geval"
	"github.com/jackdanger/deepeval-go/testcase"
	"github.com/jackdanger/deepeval-go/testutil"
)

const (
	stepsJSON = `{"steps": ["Step 1: Check if the output answers the question.", "Step 2: Verify factual accuracy."]}`
	scoreJSON = `{"score": 8, "reason": "The answer is correct and well-reasoned."}`
	lowScore  = `{"score": 2, "reason": "The answer is mostly wrong."}`
)

func newMockLLM() *testutil.MockLLM {
	return testutil.NewMockLLM("gpt-mock").
		On("generate a list of concise evaluation steps", stepsJSON). // step generation
		On("Using the evaluation steps below", scoreJSON)              // scoring
}

func testCase() *testcase.LLMTestCase {
	return &testcase.LLMTestCase{
		Input:        "What is the capital of France?",
		ActualOutput: "Paris",
	}
}

func TestGEvalPassingScore(t *testing.T) {
	llm := newMockLLM()
	m := geval.New(
		"Does the output correctly answer the input?",
		[]testcase.Param{testcase.ParamInput, testcase.ParamActualOutput},
		llm,
	)

	r, err := m.Measure(context.Background(), testCase())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// score=8 → normalised=0.8 → above threshold 0.5
	if r.Score != 0.8 {
		t.Errorf("score = %v, want 0.8", r.Score)
	}
	if !r.Success {
		t.Error("expected success")
	}
	if r.Reason == "" {
		t.Error("reason should not be empty")
	}
}

func TestGEvalFailingScore(t *testing.T) {
	llm := testutil.NewMockLLM("gpt-mock").
		On("generate a list of concise evaluation steps", stepsJSON).
		On("Using the evaluation steps below", lowScore)

	m := geval.New(
		"Does the output correctly answer the input?",
		[]testcase.Param{testcase.ParamInput, testcase.ParamActualOutput},
		llm,
	)

	r, err := m.Measure(context.Background(), testCase())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// score=2 → normalised=0.2 → below threshold 0.5
	if r.Score != 0.2 {
		t.Errorf("score = %v, want 0.2", r.Score)
	}
	if r.Success {
		t.Error("expected failure")
	}
}

func TestGEvalPrebuiltSteps(t *testing.T) {
	// When EvaluationSteps are provided, the step-generation call should NOT happen.
	counter := testutil.NewCountingLLM(
		testutil.NewMockLLM("m").On("Using the evaluation steps below", scoreJSON),
	)

	m := geval.New(
		"criteria",
		[]testcase.Param{testcase.ParamInput, testcase.ParamActualOutput},
		counter,
	)
	m.EvaluationSteps = []string{"Step 1: check output", "Step 2: verify facts"}

	_, err := m.Measure(context.Background(), testCase())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Only one schema call should have been made (the scoring call).
	if counter.SchemaCalls() != 1 {
		t.Errorf("expected 1 schema call (scoring only), got %d", counter.SchemaCalls())
	}
}

func TestGEvalTwoLLMCalls(t *testing.T) {
	counter := testutil.NewCountingLLM(newMockLLM())
	m := geval.New(
		"criteria",
		[]testcase.Param{testcase.ParamInput, testcase.ParamActualOutput},
		counter,
	)

	_, err := m.Measure(context.Background(), testCase())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Without pre-built steps: 1 step-generation call + 1 scoring call = 2.
	if counter.SchemaCalls() != 2 {
		t.Errorf("expected 2 schema calls, got %d", counter.SchemaCalls())
	}
}

func TestGEvalErrorOnLLMFailure(t *testing.T) {
	m := geval.New(
		"criteria",
		[]testcase.Param{testcase.ParamInput, testcase.ParamActualOutput},
		testutil.NewErrorLLM("timeout"),
	)
	_, err := m.Measure(context.Background(), testCase())
	if err == nil {
		t.Fatal("expected error when LLM fails")
	}
}

func TestGEvalMissingRequiredParam(t *testing.T) {
	m := geval.New(
		"criteria",
		[]testcase.Param{testcase.ParamExpectedOutput},
		testutil.NewMockLLM("m"),
	)
	tc := &testcase.LLMTestCase{Input: "q", ActualOutput: "a"} // no ExpectedOutput
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error for missing ExpectedOutput")
	}
}

func TestGEvalNoCriteriaNoStepsError(t *testing.T) {
	m := &geval.GEval{
		BaseMetric:       metrics.NewBaseMetric(),
		EvaluationParams: []testcase.Param{testcase.ParamActualOutput},
		Model:            testutil.NewMockLLM("m"),
		// Neither Criteria nor EvaluationSteps are set.
	}
	tc := &testcase.LLMTestCase{ActualOutput: "a"}
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error when neither Criteria nor EvaluationSteps are set")
	}
}

func TestGEvalInvalidScoreJSON(t *testing.T) {
	llm := testutil.NewMockLLM("m").
		On("generate a list of concise evaluation steps", stepsJSON).
		On("Using the evaluation steps below", `not json at all`)

	m := geval.New("criteria", []testcase.Param{testcase.ParamActualOutput}, llm)
	_, err := m.Measure(context.Background(), &testcase.LLMTestCase{ActualOutput: "a"})
	if err == nil {
		t.Fatal("expected error for invalid score JSON")
	}
}

func TestGEvalImplementsMetric(t *testing.T) {
	var _ metrics.Metric = geval.New("c", nil, testutil.NewMockLLM("m"))
}

func TestGEvalStrictMode(t *testing.T) {
	llm := newMockLLM()
	m := geval.New("c", []testcase.Param{testcase.ParamInput, testcase.ParamActualOutput}, llm)
	m.StrictMode = true

	r, _ := m.Measure(context.Background(), testCase())
	// score=0.8 ≥ threshold 0.5 → strict mode bumps to 1.0
	if r.Score != 1.0 {
		t.Errorf("strict mode: score = %v, want 1.0", r.Score)
	}
}
