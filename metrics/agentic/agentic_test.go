package agentic_test

import (
	"context"
	"testing"

	"github.com/jackdanger/deepeval-go/metrics"
	"github.com/jackdanger/deepeval-go/metrics/agentic"
	"github.com/jackdanger/deepeval-go/testcase"
	"github.com/jackdanger/deepeval-go/testutil"
)

// ---------------------------------------------------------------------------
// ToolCorrectness
// ---------------------------------------------------------------------------

func TestToolCorrectnessAllMatch(t *testing.T) {
	m := agentic.NewToolCorrectness()
	tc := &testcase.LLMTestCase{
		ExpectedTools: []testcase.ToolCall{{Name: "search"}, {Name: "calc"}},
		ToolsCalled:   []testcase.ToolCall{{Name: "search"}, {Name: "calc"}},
	}
	r, err := m.Measure(context.Background(), tc)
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

func TestToolCorrectnessHalfMatch(t *testing.T) {
	m := agentic.NewToolCorrectness()
	tc := &testcase.LLMTestCase{
		ExpectedTools: []testcase.ToolCall{{Name: "search"}, {Name: "calc"}},
		ToolsCalled:   []testcase.ToolCall{{Name: "search"}, {Name: "other"}},
	}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// intersection={"search"} (1), union={"search","calc","other"} (3) → 1/3
	want := 1.0 / 3.0
	if r.Score != want {
		t.Errorf("score = %v, want %v", r.Score, want)
	}
}

func TestToolCorrectnessNoExpected(t *testing.T) {
	m := agentic.NewToolCorrectness()
	tc := &testcase.LLMTestCase{
		ToolsCalled: []testcase.ToolCall{{Name: "search"}},
	}
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error for empty ExpectedTools")
	}
}

func TestToolCorrectnessImplementsMetric(t *testing.T) {
	var _ metrics.Metric = agentic.NewToolCorrectness()
}

// ---------------------------------------------------------------------------
// TaskCompletion
// ---------------------------------------------------------------------------

func TestTaskCompletionPass(t *testing.T) {
	llm := testutil.NewMockLLM("mock").OnDefault(`{"score":9,"reason":"done"}`)
	m := agentic.NewTaskCompletion(llm)
	tc := &testcase.LLMTestCase{Input: "Do something", ActualOutput: "I did it."}

	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r.Score != 0.9 {
		t.Errorf("score = %v, want 0.9", r.Score)
	}
	if !r.Success {
		t.Error("expected success")
	}
}

func TestTaskCompletionFail(t *testing.T) {
	llm := testutil.NewMockLLM("mock").OnDefault(`{"score":2,"reason":"incomplete"}`)
	m := agentic.NewTaskCompletion(llm)
	tc := &testcase.LLMTestCase{Input: "Do something", ActualOutput: "I tried."}

	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r.Score != 0.2 {
		t.Errorf("score = %v, want 0.2", r.Score)
	}
	if r.Success {
		t.Error("expected failure")
	}
}

func TestTaskCompletionLLMError(t *testing.T) {
	m := agentic.NewTaskCompletion(testutil.NewErrorLLM("timeout"))
	tc := &testcase.LLMTestCase{Input: "Do something", ActualOutput: "I tried."}
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error when LLM fails")
	}
}

func TestTaskCompletionMissingInput(t *testing.T) {
	llm := testutil.NewMockLLM("mock").OnDefault(`{"score":5,"reason":"ok"}`)
	m := agentic.NewTaskCompletion(llm)
	tc := &testcase.LLMTestCase{ActualOutput: "something"} // no Input
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error for missing Input")
	}
}

// ---------------------------------------------------------------------------
// JsonCorrectness
// ---------------------------------------------------------------------------

func TestJsonCorrectnessValidObject(t *testing.T) {
	m := agentic.NewJsonCorrectness()
	tc := &testcase.LLMTestCase{ActualOutput: `{"key":"val"}`}
	r, err := m.Measure(context.Background(), tc)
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

func TestJsonCorrectnessValidArray(t *testing.T) {
	m := agentic.NewJsonCorrectness()
	tc := &testcase.LLMTestCase{ActualOutput: `[1,2,3]`}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r.Score != 1.0 {
		t.Errorf("score = %v, want 1.0", r.Score)
	}
}

func TestJsonCorrectnessInvalid(t *testing.T) {
	m := agentic.NewJsonCorrectness()
	tc := &testcase.LLMTestCase{ActualOutput: "not json"}
	r, err := m.Measure(context.Background(), tc)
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

func TestJsonCorrectnessEmpty(t *testing.T) {
	m := agentic.NewJsonCorrectness()
	tc := &testcase.LLMTestCase{ActualOutput: ""}
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error from ValidateParams for empty ActualOutput")
	}
}

func TestJsonCorrectnessImplementsMetric(t *testing.T) {
	var _ metrics.Metric = agentic.NewJsonCorrectness()
}

// ---------------------------------------------------------------------------
// ArgumentCorrectness
// ---------------------------------------------------------------------------

func TestArgumentCorrectnessAllMatch(t *testing.T) {
	llm := testutil.NewMockLLM("mock").OnDefault(`{"verdicts":[{"tool":"search","verdict":"yes","reason":"ok"}]}`)
	m := agentic.NewArgumentCorrectness(llm)
	tc := &testcase.LLMTestCase{
		ExpectedTools: []testcase.ToolCall{{Name: "search", InputParams: map[string]any{"q": "golang"}}},
		ToolsCalled:   []testcase.ToolCall{{Name: "search", InputParams: map[string]any{"q": "golang"}}},
	}
	r, err := m.Measure(context.Background(), tc)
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

func TestArgumentCorrectnessHalf(t *testing.T) {
	llm := testutil.NewMockLLM("mock").OnDefault(`{"verdicts":[{"tool":"search","verdict":"yes","reason":"ok"},{"tool":"calc","verdict":"no","reason":"bad"}]}`)
	m := agentic.NewArgumentCorrectness(llm)
	tc := &testcase.LLMTestCase{
		ExpectedTools: []testcase.ToolCall{{Name: "search"}, {Name: "calc"}},
		ToolsCalled:   []testcase.ToolCall{{Name: "search"}, {Name: "calc"}},
	}
	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r.Score != 0.5 {
		t.Errorf("score = %v, want 0.5", r.Score)
	}
}

func TestArgumentCorrectnessLLMError(t *testing.T) {
	m := agentic.NewArgumentCorrectness(testutil.NewErrorLLM("timeout"))
	tc := &testcase.LLMTestCase{
		ExpectedTools: []testcase.ToolCall{{Name: "search"}},
		ToolsCalled:   []testcase.ToolCall{{Name: "search"}},
	}
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error when LLM fails")
	}
}

func TestArgumentCorrectnessMissingTools(t *testing.T) {
	llm := testutil.NewMockLLM("mock").OnDefault(`{"verdicts":[]}`)
	m := agentic.NewArgumentCorrectness(llm)
	tc := &testcase.LLMTestCase{
		ToolsCalled: []testcase.ToolCall{{Name: "search"}},
		// ExpectedTools is empty
	}
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error for empty ExpectedTools")
	}
}

// ---------------------------------------------------------------------------
// PromptAlignment
// ---------------------------------------------------------------------------

func TestPromptAlignmentPass(t *testing.T) {
	llm := testutil.NewMockLLM("mock").OnDefault(`{"score":8,"reason":"aligned"}`)
	m := agentic.NewPromptAlignment(llm)
	m.Instructions = []string{"Be concise", "Use bullet points"}
	tc := &testcase.LLMTestCase{Input: "Summarise Go.", ActualOutput: "- Fast\n- Compiled\n- Simple"}

	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r.Score != 0.8 {
		t.Errorf("score = %v, want 0.8", r.Score)
	}
	if !r.Success {
		t.Error("expected success")
	}
}

func TestPromptAlignmentFail(t *testing.T) {
	llm := testutil.NewMockLLM("mock").OnDefault(`{"score":1,"reason":"ignored instructions"}`)
	m := agentic.NewPromptAlignment(llm)
	tc := &testcase.LLMTestCase{Input: "Summarise Go.", ActualOutput: "Go is a programming language made by Google."}

	r, err := m.Measure(context.Background(), tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r.Score != 0.1 {
		t.Errorf("score = %v, want 0.1", r.Score)
	}
	if r.Success {
		t.Error("expected failure")
	}
}

func TestPromptAlignmentLLMError(t *testing.T) {
	m := agentic.NewPromptAlignment(testutil.NewErrorLLM("timeout"))
	tc := &testcase.LLMTestCase{Input: "Summarise Go.", ActualOutput: "Go is great."}
	_, err := m.Measure(context.Background(), tc)
	if err == nil {
		t.Fatal("expected error when LLM fails")
	}
}

func TestPromptAlignmentImplementsMetric(t *testing.T) {
	var _ metrics.Metric = agentic.NewPromptAlignment(testutil.NewMockLLM("mock"))
}
